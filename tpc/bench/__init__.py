"""
Correctness gates, work studies and timings. Run each as `python -m tpc.bench.<name>` from the repository root; `--help` prints
what a module measures and how to run it.

    common            shared: run ids, append-only records, GPU lock, sleep inhibitor, clock pin, monitor, CUDA-graph timing
    states            captures hidden states and head weights from a model (the input of the head and spec benchmarks)
    head_check        correctness gate of the Triton head
    head_adversarial  adversarial suite for the Triton head
    head              head latency
    head_bits         could the head's first pass read less? Fewer bits, fewer dimensions, turned (rotated, fitted) axes
    int4_gptq         a calibrated 4-bit copy of the head, the baseline for the approximate Marlin INT4 head
    spec              speculative verification: step time and seed study
    indexer           indexer pruning study, on synthetic or captured tensors
    indexer_capture   records the queries and block keys a model's indexers score
    indexer_turned    work study on captured indexer tensors: plain first pass, spectrum, first pass in turned axes
    retrieval         retrieval: pruning study and kernel time
    rotation          work study of the certified search in turned axes with unequal bits (PyTorch, no time)
    turned            gate, work and time of the kernel whose first pass runs in turned axes
    embeddings        embeds (question, passage) pairs: the small retrieval set
    embed_beir        embeds a public BEIR set: the large retrieval set
    faiss_cmp         retrieval against FAISS's exact GPU search (faiss_child is the FAISS side, in its own environment)
    power_check       sampled GPU power against the GPU's energy counter
    energy            joules per token and per correct answer, from recorded runs (no GPU)
    suite             the gates and the main benchmarks behind one command
"""
