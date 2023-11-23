Outdated!
single_crop_dataloader: Quick but noisy... It is quick because it takes 1 crop per image. It is noisy because the crop can start from any frame number and at any location on the frame
entire_image_dataloader: Only used for inference... Breaks down the entire image into smaller crops (e.g. 1024x1024 image into 4x4 256x256 crops)