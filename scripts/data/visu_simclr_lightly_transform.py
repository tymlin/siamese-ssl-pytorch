import matplotlib.pyplot as plt
from lightly.transforms.simclr_transform import SimCLRTransform
from lightly.utils.debug import plot_augmented_images
from PIL import Image

from siamese_ssl.data import CIFAR10_MEAN, CIFAR10_STD, CIFAR10Dataset, DatasetSplit
from siamese_ssl.loggers import logger
from siamese_ssl.utils.torch_utils import seed_everything

SEED: int = 42
SPLIT: DatasetSplit = DatasetSplit.TRAIN
SHOW_PLOT: bool = True
NUM_IMAGES: int = 10

if __name__ == "__main__":
    seed_everything(SEED)
    # normalize = {"mean": CIFAR10_MEAN, "std": CIFAR10_STD}
    transform = SimCLRTransform(input_size=32, gaussian_blur=0.0, cj_strength=0.5, normalize=None)
    dataset = CIFAR10Dataset(split=SPLIT, transform=transform, seed=SEED)

    input_images = [Image.fromarray(dataset.get_raw_image(index)) for index in range(NUM_IMAGES)]

    views = [[view_transform(image) for image in input_images] for view_transform in transform.transforms]

    fig, axes = plt.subplots(3, NUM_IMAGES, figsize=(3 * NUM_IMAGES, 9), squeeze=False)
    for index, original in enumerate(input_images):
        target = dataset.get_raw_target(index)
        view1 = views[0][index]
        view2 = views[1][index]
        logger.info(f"Sample {index}: view shapes {view1.shape}, {view2.shape}; label: {target}")

        images = (original, view1.permute(1, 2, 0).numpy(), view2.permute(1, 2, 0).numpy())
        for row, (image, title) in enumerate(zip(images, ("Original", "View 1", "View 2"), strict=True)):
            axes[row, index].imshow(image)
            axes[row, index].set_title(f"{dataset.classes_int2str[target]}\n{title}")
            axes[row, index].axis("off")

    plt.tight_layout()
    if SHOW_PLOT:
        plt.show()
    plt.close(fig)

    seed_everything(SEED)
    lightly_fig = plot_augmented_images(input_images, transform)

    if SHOW_PLOT:
        plt.show()
    plt.close(lightly_fig)
