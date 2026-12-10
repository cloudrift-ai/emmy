"""The nodes a change re-keyed, held as strict expected failures until the record run and the refit that follow it.

Fusing the Loop kernels no path joins (cloudrift-ai/emmy#1531), and then the kernels a stored edge joins, a recurrence
or a running sum on one side (cloudrift-ai/emmy#1533), changed the root kernels of many traced programs. Every golden
and candidate file is restamped since (cloudrift-ai/emmy#1539, and again by cloudrift-ai/emmy#1550): a program whose
roots changed holds no kernel in its file, and so has no fresh-lowering node, until a record run on the file's card
adds its roots. Five nodes are left that read what those files no longer hold. The four nodes of the reproduction
gate's proxy hold the placement prior to the RTX 5090 golden's decisions, and the weights are not refit to the
restamped goldens yet. The restamp test of a carried kernel's rows reads the first kernel of that golden that carries
a state under a scoped key, and every such root was dropped. The refit takes the proxy off this list and the record of
the RTX 5090 golden the last node. Exact node ids only: a node that comes back green fails until its id is removed,
and a node red for any other reason is never added.
"""

REASON = (
    "waits for the record of the roots the fusion of loops regrouped (cloudrift-ai/emmy#1531, cloudrift-ai/emmy#1533) "
    "and for the refit of the priors on the recorded goldens"
)

NODE_IDS = frozenset(
    {
        "tests/compiler/pipeline/search/prior/test_reproduction.py::test_the_shipped_placement_prior_reproduces_a_proxy[rtx5090_sm120.json/proxy/0]",
        "tests/compiler/pipeline/search/prior/test_reproduction.py::test_the_shipped_placement_prior_reproduces_a_proxy[rtx5090_sm120.json/proxy/1]",
        "tests/compiler/pipeline/search/prior/test_reproduction.py::test_the_shipped_placement_prior_reproduces_a_proxy[rtx5090_sm120.json/proxy/2]",
        "tests/compiler/pipeline/search/prior/test_reproduction.py::test_the_shipped_placement_prior_reproduces_a_proxy[rtx5090_sm120.json/proxy/3]",
        "tests/compiler/pipeline/search/test_golden.py::test_restamp_keys_a_carried_kernels_rows_against_its_serial_form",
    }
)
