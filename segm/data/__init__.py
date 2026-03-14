# Lazy imports to avoid mmseg dependency when not needed
def __getattr__(name):
    if name == "Loader":
        from segm.data.loader import Loader

        return Loader
    elif name == "ImagenetDataset":
        from segm.data.imagenet import ImagenetDataset

        return ImagenetDataset
    elif name == "ADE20KSegmentation":
        from segm.data.ade20k import ADE20KSegmentation

        return ADE20KSegmentation
    elif name == "PascalContextDataset":
        from segm.data.pascal_context import PascalContextDataset

        return PascalContextDataset
    elif name == "CityscapesDataset":
        from segm.data.cityscapes import CityscapesDataset

        return CityscapesDataset
    elif name == "KaggleSegmentation":
        from segm.data.Kaggle import KaggleSegmentation

        return KaggleSegmentation
    elif name == "DACL10KSegmentation":
        from segm.data.DACL10K import DACL10KSegmentation

        return DACL10KSegmentation
    raise AttributeError(f"module 'segm.data' has no attribute '{name}'")
