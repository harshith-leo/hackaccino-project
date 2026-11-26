import albumentations as A

def get_train_transform(img_size):
    return A.Compose([
        A.LongestMaxSize(max_size=512),
        A.PadIfNeeded(min_height=512, min_width=512),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.5),
        A.GaussNoise(p=0.3),
        A.Affine(scale=(0.9,1.1), rotate=(-10,10), p=0.5),
    ])

def get_val_transform(img_size):
    return A.Compose([
        A.LongestMaxSize(max_size=512),
        A.PadIfNeeded(min_height=512, min_width=512),
    ])