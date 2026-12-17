FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends openssh-client \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir fastapi uvicorn pyyaml aiohttp rich websockets jsonschema

RUN useradd --create-home agentd
WORKDIR /opt/agentd
COPY --chown=agentd:agentd agentd/ /opt/agentd/
RUN chmod 755 /opt/agentd/bootstrap-nemohermes.sh /opt/agentd/mcp-wrapper.sh

USER agentd
ENV PYTHONPATH=/opt/agentd
EXPOSE 9118 9119

CMD ["python3", "/opt/agentd/daemon.py", "serve", "--host", "0.0.0.0", "--port", "9118"]
