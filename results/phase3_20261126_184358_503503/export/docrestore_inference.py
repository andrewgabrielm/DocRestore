# Utilities for padding, image conversion and inference.
import math
import numpy as np
import torch
from PIL import Image

# Disable gradient tracking to reduce inference cost.
@torch.inference_mode()
def restore_document(image, model, patch=128, stride=96, batch=32, device=None):
    """Grayscale uint8/PIL input; native-resolution float32 [0,1] output."""
    # Convert PIL inputs to grayscale uint8; validate array inputs below.
    if isinstance(image, Image.Image): image=np.asarray(image.convert('L'),dtype=np.uint8)
    a=np.asarray(image)
    if a.ndim!=2 or a.dtype!=np.uint8: raise ValueError('Expected grayscale uint8 image or PIL image')
    # Require patch size divisible by four for the two downsampling layers.
    if patch%4 or not 0<stride<=patch: raise ValueError('Invalid patch/stride')
    # Pad the original image to fit a complete sliding grid.
    h,w=a.shape
    ph=patch+math.ceil(max(0,h-patch)/stride)*stride
    pw=patch+math.ceil(max(0,w-patch)/stride)*stride
    padded=np.pad(a,((0,ph-h),(0,pw-w)),constant_values=255)
    # List every overlapping patch coordinate.
    pos=[(i,j) for i in range(0,ph-patch+1,stride) for j in range(0,pw-patch+1,stride)]
    # Keep sums and coverage counts to average overlaps.
    total=np.zeros((ph,pw),np.float32); count=np.zeros_like(total)
    device=next(model.parameters()).device if device is None else torch.device(device)
    # Use evaluation mode so the VAE decodes the latent mean.
    model.eval()
    # Process the page in mini-batches to control device memory.
    for start in range(0,len(pos),batch):
        coords=pos[start:start+batch]
        arr=np.stack([padded[i:i+patch,j:j+patch] for i,j in coords])
        # Add a grayscale channel and normalize uint8 pixels to [0,1].
        t=torch.from_numpy(arr)[:,None].to(device,dtype=torch.float32)/255
        # Keep only reconstructed pixels and move them back to CPU.
        out=model(t)[0][:,0].cpu().numpy()
        # Place predicted patches back at their original coordinates.
        for p,(i,j) in zip(out,coords):
            total[i:i+patch,j:j+patch]+=p; count[i:i+patch,j:j+patch]+=1
    # Check complete coverage before dividing by the counts.
    if count.min()<=0: raise RuntimeError('Uncovered pixels')
    # Average overlaps, crop padding and return the original image dimensions.
    return (total/count)[:h,:w]
