# pip install diffusers transformers accelerate torch clean-fid
# CLIP-guided diffusion for text-to-image generation with FID evaluation

from diffusers import StableDiffusionPipeline
import torch
import os
from cleanfid import fid


def generate_images(prompts, model_name='runwayml/stable-diffusion-v1-5', num_images_per_prompt=2, output_dir='generated_images'):
    pipe = StableDiffusionPipeline.from_pretrained(model_name, torch_dtype=torch.float16)
    pipe = pipe.to('cpu')  # Use CPU since no GPU
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    generated_files = []
    for i, prompt in enumerate(prompts):
        for j in range(num_images_per_prompt):
            image = pipe(prompt, guidance_scale=7.5, num_inference_steps=20).images[0]
            filename = f"{output_dir}/image_{i}_{j}.png"
            image.save(filename)
            generated_files.append(filename)
            print(f'Saved {filename}')
    
    return generated_files


def evaluate_with_fid(image_dir, reference='cifar10'):
    # Compute FID against CIFAR-10 as reference
    fid_score = fid.compute_fid(image_dir, reference)
    print(f"FID Score (vs {reference}): {fid_score}")
    
    # Also compute Inception Score for quality
    is_score = fid.compute_is(image_dir)
    print(f"Inception Score: {is_score}")
    
    return fid_score, is_score


if __name__ == "__main__":
    prompts = [
        "A painting of a fox on a beach",
        "A futuristic city at sunset",
        "A cat wearing sunglasses"
    ]
    
    output_dir = 'generated_images'
    generated_files = generate_images(prompts, num_images_per_prompt=2, output_dir=output_dir)
    
    # Evaluate
    evaluate_with_fid(output_dir)
