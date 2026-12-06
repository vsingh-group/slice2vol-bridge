import os
import numpy as np
import h5py
import time
from tqdm import tqdm
import concurrent.futures
import signal
import sys
import threading

# Global flag for graceful shutdown
shutdown_requested = False
file_lock = threading.Lock()

def signal_handler(signum, frame):
    """Handle termination signals gracefully."""
    global shutdown_requested
    print(f"\n\nReceived signal {signum}. Saving partial results and shutting down gracefully...")
    shutdown_requested = True

def normalize_mri(volume):
    """Percentile-based normalization to [-1, 1]."""
    lower = np.percentile(volume, 1)
    upper = np.percentile(volume, 99)
    volume = np.clip(volume, lower, upper)
    volume = (volume - lower) / (upper - lower + 1e-8)
    volume = volume * 2 - 1
    return volume

def process_predicted_volume(vol_idx, npy_path, subject_id):
    """
    Process a single predicted volume and return the processed data.

    Args:
        vol_idx: Index of the volume
        npy_path: Path to the .npy file
        subject_id: Subject ID extracted from path

    Returns:
        Dictionary with processed volume data
    """
    result = {
        "vol_idx": vol_idx,
        "npy_path": npy_path,
        "subject_id": subject_id,
        "success": False,
        "volume": None,
        "shape": None,
        "error": None,
        "valid_slices": []
    }

    try:
        # Load the .npy file
        volume_data = np.load(npy_path)
        if volume_data.shape != (256, 256, 2048):
            raise ValueError(f"Expected a (256, 256, 2048) coronal super-resolution volume, got {volume_data.shape}")

        # Convert to float32 if needed
        if volume_data.dtype != np.float32:
            volume_data = volume_data.astype(np.float32)

        print(f"Volume {vol_idx} ({subject_id}): shape={volume_data.shape}")

        # Normalize the volume
        volume = normalize_mri(volume_data)

        # Store the result
        result["volume"] = volume
        result["shape"] = volume.shape
        result["success"] = True

        # Axis 2 of the LIA volume runs posterior to anterior.
        si_axis = 2
        is_top_down = True

        result["si_axis"] = si_axis
        result["is_top_down"] = is_top_down

        # Find valid coronal slices along the posterior-to-anterior axis
        num_slices = volume.shape[si_axis]

        # Calculate central portion of brain (exclude empty slices at top and bottom)
        # Focus on the middle 75% of slices where most brain tissue exists
        start_slice = int(num_slices * 1/16)   # Start at 1/16 from bottom
        end_slice = int(num_slices * 13/16)    # End at 13/16 from bottom

        # Store slice range info
        result["slice_range"] = (start_slice, end_slice)

        for slice_idx in range(start_slice, end_slice):
            # Extract the slice data based on the superior-inferior axis
            if si_axis == 0:
                slice_data = volume[slice_idx, :, :]
            elif si_axis == 1:
                slice_data = volume[:, slice_idx, :]
            else:  # si_axis == 2
                slice_data = volume[:, :, slice_idx]

            # Calculate slice position as percentage through brain
            slice_position = (slice_idx - start_slice) / max(1, (end_slice - start_slice - 1))

            # Only include slices with sufficient brain tissue
            # Count non-background pixels (assuming background is close to -1 after normalization)
            brain_pixels = np.sum(slice_data > -0.5)
            min_pixels_required = slice_data.shape[0] * slice_data.shape[1] * 0.005  # At least 0.5% brain content

            if brain_pixels > min_pixels_required:
                # Store slice info with metadata
                result["valid_slices"].append({
                    "vol_idx": vol_idx,
                    "slice_idx": slice_idx,
                    "slice_position": slice_position,
                    "brain_content_ratio": brain_pixels / (slice_data.shape[0] * slice_data.shape[1])
                })

    except Exception as e:
        result["error"] = str(e)
        result["volume"] = None
        result["shape"] = None
        result["success"] = False
        print(f"Error processing NPY: {npy_path}: {e}")

    return result

def find_predicted_volumes(base_dir, filename="predicted_volume_superres.npy"):
    """
    Find all predicted volume files and extract subject IDs.
    Subject ID is the name of the directory that directly contains the npy file.

    Args:
        base_dir: Base directory to search
        filename: Name of the volume file to look for

    Returns:
        List of tuples (npy_path, subject_id)
    """
    print(f"Searching for '{filename}' under {base_dir} ...")
    volume_data = []
    for root, dirs, files in os.walk(base_dir):
        if filename in files:
            npy_path = os.path.join(root, filename)
            subject_id = os.path.basename(root)
            volume_data.append((npy_path, subject_id))

    volume_data.sort(key=lambda x: x[1])
    print(f"Found {len(volume_data)} files.")
    return volume_data

def get_processed_volumes(cache_file):
    """Get set of already processed volume indices from cache file."""
    if not os.path.exists(cache_file):
        return set()

    try:
        with h5py.File(cache_file, 'r') as f:
            if "volumes" not in f:
                return set()

            volumes_group = f["volumes"]
            processed = set()
            for key in volumes_group.keys():
                if key.startswith("vol_"):
                    vol_idx = int(key.split("_")[1])
                    processed.add(vol_idx)
            return processed
    except Exception as e:
        print(f"Warning: Could not read existing cache file: {e}")
        return set()

def write_volume_to_hdf5(cache_file, result):
    """Write a single volume and its slices to HDF5 file."""
    global file_lock

    with file_lock:
        try:
            with h5py.File(cache_file, 'a') as f:
                vol_idx = result["vol_idx"]
                volumes = f["volumes"]

                # Write volume data
                if result["volume"] is not None:
                    vol_key = f"vol_{vol_idx}"

                    # Skip if already exists
                    if vol_key in volumes:
                        return True

                    vol_ds = volumes.create_dataset(
                        vol_key,
                        data=result["volume"],
                        chunks=True,
                        compression="gzip",
                        compression_opts=4
                    )

                    # Store metadata
                    vol_ds.attrs["shape"] = result["shape"]
                    vol_ds.attrs["subject_id"] = result["subject_id"]

                    if "si_axis" in result:
                        vol_ds.attrs["si_axis"] = result["si_axis"]

                    if "is_top_down" in result:
                        vol_ds.attrs["is_top_down"] = result["is_top_down"]

                    if "slice_range" in result:
                        vol_ds.attrs["slice_range"] = result["slice_range"]

                    # Write slice data incrementally
                    if result["valid_slices"]:
                        slice_data = np.array([
                            (
                                slice_info["vol_idx"],
                                slice_info["slice_idx"],
                                slice_info["slice_position"],
                                slice_info["brain_content_ratio"]
                            )
                            for slice_info in result["valid_slices"]
                        ], dtype=[
                            ('vol_idx', 'i4'),
                            ('slice_idx', 'i4'),
                            ('slice_position', 'f4'),
                            ('brain_content_ratio', 'f4')
                        ])

                        # Append to slice_map
                        if "slice_map" in f:
                            # Append to existing dataset
                            existing_data = f["slice_map"][:]
                            new_data = np.concatenate([existing_data, slice_data])
                            del f["slice_map"]
                            f.create_dataset("slice_map", data=new_data,
                                           compression="gzip", maxshape=(None,))
                        else:
                            # Create new dataset
                            f.create_dataset("slice_map", data=slice_data,
                                           compression="gzip", maxshape=(None,))

                    return True

                # If there was an error, store it
                if not result["success"]:
                    if result["error"]:
                        volumes.attrs[f"vol_{vol_idx}_error"] = result["error"]
                    return False

        except Exception as e:
            print(f"Error writing volume {result['vol_idx']} to HDF5: {e}")
            return False

    return True

def update_metadata(cache_file):
    """Update metadata based on current state of the file."""
    global file_lock

    with file_lock:
        try:
            with h5py.File(cache_file, 'a') as f:
                if "volumes" not in f or "slice_map" not in f:
                    return

                # Count processed volumes
                volumes_group = f["volumes"]
                processed_count = len([k for k in volumes_group.keys() if k.startswith("vol_")])

                # Count slices
                slice_data = f["slice_map"][:]
                total_slices = len(slice_data)

                # Update metadata
                metadata = f["metadata"] if "metadata" in f else f.create_group("metadata")
                metadata.attrs["processed_volumes"] = processed_count
                metadata.attrs["total_slices"] = total_slices

                if total_slices > 0:
                    unique_volumes = len(np.unique(slice_data['vol_idx']))
                    avg_slices_per_vol = total_slices / max(1, unique_volumes)
                    metadata.attrs["unique_volumes"] = unique_volumes
                    metadata.attrs["avg_slices_per_vol"] = avg_slices_per_vol

                metadata.attrs["last_updated"] = time.time()

        except Exception as e:
            print(f"Error updating metadata: {e}")

def create_predicted_cache_parallel(base_dir, cache_file="predicted_volume_cache.h5",
                                   num_processes=None, limit_volumes=None,
                                   filename="predicted_volume_superres.npy",
                                   resume=True):
    """
    Create a single HDF5 cache file containing all predicted volumes.
    Uses multiple processes for parallel computation with incremental saving.

    Args:
        base_dir: Base directory containing predicted volumes
        cache_file: Output HDF5 file path
        num_processes: Number of processes to use (defaults to CPU count)
        limit_volumes: Optional limit on the number of volumes to process
        filename: Name of the volume file to look for
        resume: If True, resume from existing cache file

    Returns:
        Metadata about the cache
    """
    global shutdown_requested

    # Register signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    if num_processes is None:
        num_processes = os.cpu_count()

    # Find all predicted volume files
    print("Finding predicted volume files...")
    volume_data = find_predicted_volumes(os.path.abspath(base_dir), filename)

    # Limit the number of volumes if specified
    if limit_volumes is not None:
        volume_data = volume_data[:limit_volumes]

    total_volumes = len(volume_data)
    print(f"Found {total_volumes} predicted volume files.")

    if total_volumes == 0:
        print("No volumes found! Check your base_dir and filename.")
        return None

    # Check for existing progress
    processed_volumes = set()
    if resume and os.path.exists(cache_file):
        with h5py.File(cache_file, "r") as cache:
            if list(cache["file_paths"].asstr()[:]) != [path for path, _ in volume_data]:
                raise ValueError("The input list differs from the existing cache. Use a new output path.")
        processed_volumes = get_processed_volumes(cache_file)
        print(f"Resuming from existing cache. {len(processed_volumes)} volumes already processed.")

    # Start timing
    start_time = time.time()

    # Initialize HDF5 file structure if needed
    if not os.path.exists(cache_file):
        output_shape = (256, 256, 2048)
        print(f"Using output shape: {output_shape}")

        with h5py.File(cache_file, 'w') as f:
            # Store file paths and subject IDs for reference
            dt = h5py.special_dtype(vlen=str)

            npy_paths = [item[0] for item in volume_data]
            subject_ids = [item[1] for item in volume_data]

            file_paths_ds = f.create_dataset("file_paths", (len(npy_paths),), dtype=dt)
            subject_ids_ds = f.create_dataset("subject_ids", (len(subject_ids),), dtype=dt)

            for i, (path, subject_id) in enumerate(zip(npy_paths, subject_ids)):
                file_paths_ds[i] = path
                subject_ids_ds[i] = subject_id

            # Create dataset for volume metadata
            metadata = f.create_group("metadata")
            metadata.attrs["total_volumes"] = total_volumes
            metadata.attrs["output_shape"] = output_shape
            metadata.attrs["data_type"] = "predicted_volumes"
            metadata.attrs["processed_volumes"] = 0

            # Create a group for volumes
            f.create_group("volumes")

            # Create empty slice_map dataset
            f.create_dataset("slice_map", data=np.array([], dtype=[
                ('vol_idx', 'i4'),
                ('slice_idx', 'i4'),
                ('slice_position', 'f4'),
                ('brain_content_ratio', 'f4')
            ]), compression="gzip", maxshape=(None,))

    # Filter out already processed volumes
    volumes_to_process = [
        (i, npy_path, subject_id)
        for i, (npy_path, subject_id) in enumerate(volume_data)
        if i not in processed_volumes
    ]

    print(f"Processing {len(volumes_to_process)} remaining volumes...")

    # Process volumes in parallel with incremental saving
    processed_count = len(processed_volumes)
    metadata_update_interval = 10  # Update metadata every N volumes

    # A finished worker holds a full float32 volume. Bound outstanding jobs
    # so a study-sized cache can be built without storing the cohort in RAM.
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_processes) as executor:
        with tqdm(total=len(volumes_to_process), desc="Processing volumes") as pbar:
            pending = iter(volumes_to_process[num_processes:])
            futures = [
                executor.submit(process_predicted_volume, *job)
                for job in volumes_to_process[:num_processes]
            ]
            while futures and not shutdown_requested:
                future = futures.pop(0)
                result = future.result()
                if write_volume_to_hdf5(cache_file, result):
                    processed_count += 1
                    if processed_count % metadata_update_interval == 0:
                        update_metadata(cache_file)
                else:
                    print(f"Failed to cache volume {result['vol_idx']}: {result['error']}")
                del result, future
                job = next(pending, None)
                if job is not None and not shutdown_requested:
                    futures.append(executor.submit(process_predicted_volume, *job))
                pbar.update(1)
            for future in futures:
                future.cancel()

    # Final metadata update
    print("\nFinalizing metadata...")
    update_metadata(cache_file)

    # Final statistics
    with h5py.File(cache_file, 'r') as f:
        metadata = f["metadata"]
        final_processed = metadata.attrs.get("processed_volumes", 0)
        final_slices = metadata.attrs.get("total_slices", 0)
        output_shape = metadata.attrs.get("output_shape", None)

    elapsed = time.time() - start_time
    file_size_gb = os.path.getsize(cache_file) / (1024*1024*1024)

    print(f"\nCache {'updated' if resume else 'created'} in {elapsed:.2f} seconds using {num_processes} processes")
    print(f"Cache file size: {file_size_gb:.2f} GB")

    if shutdown_requested:
        print("\n⚠️  Processing was interrupted but partial results have been saved.")
        print(f"   You can resume by running the script again with the same cache file.")

    return {
        "cache_file": cache_file,
        "volumes": final_processed,
        "expected_volumes": total_volumes,
        "slices": final_slices,
        "output_shape": output_shape,
        "interrupted": shutdown_requested
    }



if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Cache coronal slices from super-resolved ADNI volumes.")
    parser.add_argument("--base_dir", required=True, help="Root of the super-resolution outputs")
    parser.add_argument("--output", required=True, help="Output HDF5 path")
    parser.add_argument("--num_processes", type=int, default=2)
    parser.add_argument("--limit", type=int, help="Maximum number of volumes for a local check")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    result = create_predicted_cache_parallel(
        base_dir=args.base_dir,
        cache_file=args.output,
        num_processes=args.num_processes,
        limit_volumes=args.limit,
    )
    if not result or result["interrupted"] or not result["slices"]:
        sys.exit("Cache build did not finish with usable slices.")
    if result["volumes"] != result["expected_volumes"]:
        sys.exit("Cache is incomplete. Review the errors and retry with the same inputs.")
    print(f"Saved {result['volumes']} volumes and {result['slices']} slices to {args.output}.")
