softmmu_ss.add(when: 'CONFIG_FEMU_PCI', if_true: files(
  'dma.c', 'intr.c', 'nvme-util.c', 'nvme-admin.c', 'nvme-io.c', 'femu.c',
  'param.c','lib/pqueue.c', 'lib/rte_ring.c', 'lib/slab.c',
  'backend/backend.c', 'backend/dram.c', 'backend/file.c',
  'timing-model/timing.c',
  'nossd/nop.c', 'nand/nand.c',
  # TODO: open-channel support is dropped
  # 'ocssd/oc12.c', 'ocssd/oc20.c',
  'zns/zns.c',
  'bbssd/bb.c', 'bbssd/ftl.c',
  'bbssd/instattention_mapping.c', 'bbssd/instattention_io.c',
  'bbssd/instattention_native.c', 'bbssd/instattention_device.c',
  'bbssd/instattention_buffer.c',
  'bbssd/instattention_attention.c',
  'fdm_kv_layout.c', 'fdm_kv_buffer.c', 'fdm_kv_binding.c', 'fdm_kv_receive.c',
  'fdm_kv_fragment.c',
  'fdm_kv_admission.c', 'fdm_kv_ingress.c', 'fdm_kv_request.c', 'fdm_kv_consume.c',
  'fdm_kv_fragment_request.c',
  'fdm_kv_writer.c', 'fdm_kv_attention.c', 'fdm_attention_io.c', 'fdm_io_trace.c',
  'csd/memory.c', 'csd/compute.c', 'csd/sched.c', 'csd/sched_fifo.c',
  'csd/sched_rr.c', 'csd/sched_grouped_fifo.c',
  'csd/sched_grouped_rr.c', 'statistics/statistics.c'))

ubpf_src = '../../../ubpf-cemu/'
ubpf_lib = '../../ubpf-cemu/build/lib'
libubpf_include = include_directories([ubpf_src + 'vm/inc', ubpf_src + 'build/vm'])
ubpf = declare_dependency(link_args: ['-L'+ubpf_lib, '-lubpf'], include_directories: libubpf_include)
softmmu_ss.add(when: 'CONFIG_FEMU_PCI', if_true: ubpf)

softmmu_ss.add(when: 'CONFIG_FEMU_PCI', if_true: cjson)
softmmu_ss.add(when: 'CONFIG_FEMU_PCI', if_true: libdl)
softmmu_ss.add(when: 'CONFIG_FEMU_PCI', if_true: librt)
