# online/doca_flow/ — embedded-switch match comparison

A DOCA Flow sample that compares match configurations for steering flows on the BlueField-3
embedded switch. Its `meson.build` expects to sit inside the DOCA samples tree (it includes
`../../common.c`, `../../../applications/common/` and `../../../VERSION`). Build it in a
private copy of that tree, which needs no write access to `/opt`:

```bash
D=~/doca_tree; mkdir -p $D/applications
cp /opt/mellanox/doca/applications/VERSION $D/VERSION
cp -r /opt/mellanox/doca/samples $D/
cp -r /opt/mellanox/doca/applications/common $D/applications/
cp -r ~/journal_smartnic_ml/online/doca_flow $D/samples/doca_flow/flow_match_comparison
cd $D/samples/doca_flow/flow_match_comparison
meson setup /tmp/build_flow_match && ninja -C /tmp/build_flow_match
```

Tested on DOCA 3.4.0112; the binary is `/tmp/build_flow_match/doca_flow_match_comparison`.
