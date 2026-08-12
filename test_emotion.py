import torch

# HSEmotion checkpoint compatibility
_original_torch_load = torch.load

def compatible_torch_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return _original_torch_load(*args, **kwargs)

torch.load = compatible_torch_load

from hsemotion.facial_emotions import HSEmotionRecognizer

model = HSEmotionRecognizer(
    model_name="enet_b0_8_best_afew",
    device="cpu"
)

print("Model loaded successfully!")
print("Model is ready for emotion prediction.")