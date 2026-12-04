CACTI 7.0 runs behind the sram-asic preset (brief INV-02, 2026-12-04). Tool: ~/.local/opt/cacti (git 1ffd8dfb1030),
run as `./cacti -infile <cfg>` from its directory; each .out is the full console output. The .cfg files are CACTI's own
cache.cfg with four edits: size 1 MiB, technology 0.022 um (the smallest node this build accepts; 16 nm is rejected),
cache type "ram" (a scratch RAM, no tags) and the port width (output/input bus width: 32 or 512 bits).

  cacti_1MiB_22nm_bus512        itrs-hp cells, 512-bit port:  access 1.198 ns, cycle 1.619 ns, read 111.8 pJ per 64 B access
                                (0.218 pJ/bit), 296 mW leakage. 1,024 macros x 64 B / 1.619 ns = 40.5 TB/s per GiB (sram_bw 40 TB/s).
  cacti_1MiB_22nm_bus32         itrs-hp, 32-bit port: read 12.89 pJ per 32 b (0.40 pJ/bit), cycle 0.198 ns.
  cacti_1MiB_22nm_bus512_lstp   itrs-lstp (low-standby-power) cells: cycle 2.558 ns, read 136 pJ, leakage 0.25 mW.

The preset's SRAM energy per byte is not taken from these runs but from INV-05's 7 nm table (0.273 pJ/bit, range 0.146 to
0.495: results/investigation/inv05_node_energy.json of the Inference Architecture Lab); CACTI is the cross-check (0.218 pJ/bit at
22 nm). The leakage spread (0.25 mW/MiB to 296 mW/MiB, i.e. 0.25 W to 303 W per GiB) is why the preset's static power
(60 W) is the least certain number in it.
