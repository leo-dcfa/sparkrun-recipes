# Leo homelab, GLM-5.3-Flash on TensorFold, TP=4 on the 4-node switchless CX7 ring (cx7-ring4.sh, 2026-10-13).
# This directory is Leo's own copy of the kit (see ORIGIN.md); launch with ./start-tp4-switchless.sh (make glm-tf-tp4).
#
# Ring order from the head (the kit needs WORKER .. WORKER3 in it; rank 2 is the Spark across):
#   spark-f31f (rank 0) -> spark-d306 (rank 1, link C) -> aitopatom-4b9d (rank 2, across) -> spark-d23e (rank 3, link D)
WORKER=leo@10.100.200.1      # spark-d306, a neighbour: its link C address (the 2-node lanes' link)
WORKER2=leo@10.100.0.3       # aitopatom-4b9d, across the ring: its ring0 address, routed through d306
WORKER3=leo@10.100.210.4     # spark-d23e, the other neighbour: its link D address

# No LAN for now (enP7s7 unplugged, the default route is Wi-Fi): every rank's bootstrap runs on ring0, the dummy
# netdev cx7-ring4.sh gives each node (10.100.0.<octet>/32, routed round the ring over the CX7 links).
MASTER_ADDR=10.100.0.2       # the head's ring0 address
SOCKET_IFNAME=ring0

# The image already on all four nodes (built from this tree's patches). PULL=0: never fetch a prebuilt from the old
# upstream registry; if patches/ change, prepare.sh builds here from the NGC base instead.
IMAGE=tensorfold-glm53:v0.6.0-tp4
PULL=0
# Own model id so LiteLLM and the dashboard can tell the 4-Spark lane from the 2-Spark one (same :8888).
SERVED_NAME=GLM-5.3-Flash-EXL3-TP4
# KV_POOL_GIB (32), PARALLEL (8), COMM (roce, forced by start-tp4-switchless.sh), DRAFTER (dflash2): kit defaults,
# the values upstream measured on its four-Spark ring.
