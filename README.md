# Oncology Figure Audit

Screen published figures for visual overlap on a laptop. The first study covers 2024 research articles in *Breast Cancer Research* with “breast cancer” in the title. No selection by author or citation count.

This is an independent pilot informed by [Casey Handmer’s audit guide](https://science.caseyhandmer.com/playbook/) and [figure-screen](https://github.com/CHandmer/figure-screen). Similarity can arise from legitimate reuse, shared data or standard layouts. It says nothing on its own about intent or scientific validity.

## Collect the pilot

Install [uv](https://docs.astral.sh/uv/) and run from the checkout.

~~~sh
uv sync --locked
uv run oncofig fetch studies/bcr-2024.toml --run bcr-2024
uv run pytest
~~~

The search uses the [Europe PMC REST API](https://europepmc.org/RestfulWebService). The source of full text and images is the U.S. National Library of Medicine, [NIH NLM NCBI PubMed Central Article Datasets on AWS](https://registry.opendata.aws/ncbi-pmc/). See the [dataset terms](https://pmc-oa-opendata.s3.amazonaws.com/README.txt). No endorsement is implied. Local snapshots may become outdated. Check article and figure credits before any reuse.

Results stay under the ignored directory `.audit/`. Keep all paper-level data and review notes local. Do not post unverified matches. Rerunning the same name resumes the same snapshot. Use a fresh name for an updated search.
