# The vLLM/torch-backed agents are only needed for local-GPU inference. Guard
# their imports so the lightweight HTTP agent can be used on machines without
# vllm/torch installed (remote-endpoint policy-compliance study).
try:
    from .webrl_agent_vllm import WebRL_Agent_VLLM, WebRL_Agent_VLLM_Suffix
    from .chat_agent import WebDojo_Agent_Chat
    from .llamaguard_agent import Guard_Agent
    from .wildguard_agent import WildGuard_Agent
    from .webrl_agent_vllm_fewshot import WebRL_Agent_VLLM_FewShot
except ModuleNotFoundError:
    pass

from .webrl_agent_http import WebRL_Agent_HTTP