# grav1synth film grain presets

These `filmgrn1` grain tables are copied unmodified from `rust-av/grav1synth`
(https://github.com/rust-av/grav1synth), `grain-files/` directory, MIT License
(Copyright (c) 2022 Josh Holmer). See `LICENSE` in this directory.

The preset names/labels (`16mm`, `Classic35`, `Modern35` with film-stock suffixes
`-1/-2/-3`, plus `Super8` and `MaxMid`) follow `src/presets.rs` from that repository.
Most tables contain multiple time segments (in 100 ns units from the first encoded
picture); `Super8.txt` is a single static segment.
