This is a tool designed to use FFMPEG to convert all various media formats into AV1 format, both 1080p and 4K.

Current release: **V0.320** (2026-12-29).

One build for every card. The rtx50, rtx40 and rtx30 forks are merged: the installer reads the graphics card and writes the settings that suit it (RTX 50 and 40 encode AV1 on the GPU, RTX 30 and older on the CPU). See README_HARDWARE.md.
Full history in CHANGELOG.md; every setting is explained in AV1_Pipeline_instructions.txt.

It will detect the format, frames, cropping, and all aspects of the input video, then calibrate itself to only render active lines.

It will upscale anything below 1080 lines to 1080 with an AI upscaler (Real-ESRGAN, run as a TensorRT engine when TensorRT is installed). An HDR source below 1080 lines keeps its own size instead, since the AI upscaler works on SDR only, and so does a picture only a few lines short of 1080 (1072 and up).

It will pass through footage already 1080p.

It will pass through anything above 1080 lines at its own size (4K stays 4K, a scope film keeps its lines); only a picture taller than 2160 lines comes down to 2160. Set target_res = 1080 (or 720, 480) to bring everything to that height instead. The "Cap at target" box makes the target a hard ceiling for files that are already AV1 as well.

A file that is already AV1 at full height keeps its picture untouched; its audio, subtitles, name and tags are still done.

HDR sources keep their own HDR (HDR10, Dolby Vision as HDR10, HLG as PQ). SDR stays SDR.

Films from 1080p to 2160p and over aim for 10 GB (the picture alone), at the best quality that fits. A film whose source is 10 GB or less is already highly compressed, so it is encoded to its source's own size instead of being shrunk. A very grainy or very long film may go over 10 GB rather than lose detail. A film the AI upscaler enlarges is the exception and has its own limits, below.

It will keep files from growing: a file that is not AI upscaled may not come out bigger than its source, and an AI upscale at most +50% (+100% for 720p sources). A film from 1080p up that is not upscaled has no leeway on that; everything else has a 10% tolerance. Only the picture is measured; audio is not counted. An encode heading past its cap is stopped early and re-encoded tighter rather than finished and thrown away.

It will pull metadata, and create an info sidecar. The file and folder names decide which film it is; TMDB and a check of the first ten minutes' frames confirm it where they can.

It will sort audio tracks to only English and Japanese (for anime), putting English first. Track 1 is a dialogue-boosted English stereo track; track 2 is the original English master, copied untouched; track 3 is the Japanese original.

It will generate subtitles in both English and translated to Japanese automagically.

Animation is detected per film and gets a light sharpen to undo upscale blur; live action is never sharpened.

It keeps a log of every finished film (films_processed.csv in the output folder), sets aside a lower-quality duplicate of a film it has already finished, and moves a source to a "faulted" folder when its finished picture fails the checks.

Only one GPU job runs at a time (encode, upscale, transcription or frame check); the next film's CPU work is prepared alongside it.

Still very much in alpha.
Designed for RTX 40/50 series NVIDIA GPUs (AV1 encoding on the GPU), with CUDA. An RTX 30 or older card falls back to the CPU encoder.

**Install:** Windows - run AV1PipelineSetup.exe. macOS - AV1PipelineSetup-macOS.command (see unix/README_macOS.md).
After installing, put your own TMDB API key in av1_pipeline_config.txt (tmdb_api_key =) if you want films named and tagged automatically.

Enjoy.
