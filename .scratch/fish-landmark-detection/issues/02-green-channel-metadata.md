# Green channel from LIF metadata

Status: resolved
Type: research
Blocked by:

## Question

How can the CLI determine which channel is "green" from the LIF metadata, without hard-coding an index?

Facts to establish:
- What channel metadata the LIF format actually carries (names, colours, LUTs, excitation/emission wavelengths, acquisition order) and where it lives.
- Whether `readlif` exposes it; if not, how to parse the LIF XML/header directly.
- Whether the provided files carry usable metadata, and whether the green channel is consistent across batches.
- A deterministic fallback when metadata is absent, plus how `--channel` overrides it.

Deliverable: a research note with primary sources and a recommended resolution rule for the CLI.

## Answer

The LIF XML header carries a per-channel display-colour name at
`Data/Image/ImageDescription/Channels/ChannelDescription/@LUTName` (`Blue`,
`Green`, `Red`, `Gray`). It is the only per-channel colour descriptor; there is
no per-channel wavelength/dye data. `readlif` does not expose it, but
`LifFile.xml_root` exposes the raw XML. Resolve the unique channel whose
`LUTName` is case-insensitively `"Green"` (do not hard-code an index).
`--channel N` (0-based, matching `get_frame(c=N)`) overrides metadata; if no
unique Green exists, require `--channel` rather than guessing.

Validated on all 17 LIF files (2,344 image elements): every one of the 2,300
three-channel frames resolves to green index **1**; the 44 exceptions are Leica
derived `Gray` images (DepthMap / Multi Focus) in `Batch1/60-1.lif` and have no
green channel. One Batch6 image has reversed LUT order
(`Red,Green,Blue`) but green is still index 1, so resolve per image, not per
file. `.lifext` sidecars have empty LUT names and should be ignored.

Details and code: [research/02-green-channel-metadata.md](../research/02-green-channel-metadata.md).
