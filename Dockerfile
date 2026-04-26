FROM continuumio/miniconda3

WORKDIR /app

COPY environment.yml .

RUN conda env create -f environment.yml && \
    conda clean -afy

COPY . .

ENV PATH=/opt/conda/envs/app-env/bin:$PATH

EXPOSE 8000 8501
