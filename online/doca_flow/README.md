# online/doca_flow/ — embedded-switch match comparison

A DOCA Flow sample that compares match configurations for steering flows on the BlueField-3
embedded switch. Its `meson.build` expects to sit inside the DOCA samples tree (it includes
`../../common.c` and `../../../applications/common/`).

```bash
sudo cp -r . /opt/mellanox/doca/samples/doca_flow/flow_match_comparison
cd /opt/mellanox/doca/samples/doca_flow/flow_match_comparison
meson setup /tmp/build_flow_match && ninja -C /tmp/build_flow_match
```
