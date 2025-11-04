from PIL import Image
from pathlib import Path

# Convert all images in data/cat to jpg
for img_path in Path('data/cat').glob('*'):
    try:
        if img_path.suffix.lower() != '.jpg':
            img = Image.open(img_path)
            # Convert to RGB (in case it's RGBA or other format)
            if img.mode != 'RGB':
                img = img.convert('RGB')
            # Save as jpg
            new_path = img_path.with_suffix('.jpg')
            img.save(new_path, 'JPEG')
            img_path.unlink()  # Delete original
            print(f"Converted {img_path.name}")
    except Exception as e:
        print(f"Failed to convert {img_path.name}: {e}")

# Convert all images in data/not_cat to jpg
for img_path in Path('data/not_cat').glob('*'):
    try:
        if img_path.suffix.lower() != '.jpg':
            img = Image.open(img_path)
            if img.mode != 'RGB':
                img = img.convert('RGB')
            new_path = img_path.with_suffix('.jpg')
            img.save(new_path, 'JPEG')
            img_path.unlink()
            print(f"Converted {img_path.name}")
    except Exception as e:
        print(f"Failed to convert {img_path.name}: {e}")

print("Done converting!")