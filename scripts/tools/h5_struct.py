import h5py
import sys

def print_hdf5_structure(name, obj, indent=0):
    """
    Callback function for h5py.File.visititems to display groups and datasets.
    """
    spacing = "  " * indent
    # Get just the base name of the item
    base_name = name.split('/')[-1]
    
    if isinstance(obj, h5py.Group):
        print(f"{spacing}📂 {base_name}/")
    elif isinstance(obj, h5py.Dataset):
        print(f"{spacing}📄 {base_name}  (shape: {obj.shape}, dtype: {obj.dtype})")

def display_hdf5_tree(file_path):
    """
    Opens an HDF5 file and prints its structure recursively.
    """
    try:
        with h5py.File(file_path, 'r') as h5_file:
            print(f"\nStructure of '{file_path}':")
            print("=" * 50)
            print("📂 / (Root)")
            
            def visitor(name, obj):
                # depth = name.count('/') + 1
                print_hdf5_structure(name, obj, indent=depth)
                
            h5_file.visititems(visitor)
            print("=" * 50 + "\n")
            
    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found.")
    except Exception as e:
        print(f"Error reading file: {e}")

if __name__ == "__main__":
    # Replace 'example.h5' with your HDF5 file path, or pass it via command line
    if len(sys.argv) > 1:
        filepath = sys.argv[1]
    else:
        filepath = "docs/datasets/hybrid_place_dataset.hdf5"  # <--- Put your default filename here
        
    display_hdf5_tree(filepath)