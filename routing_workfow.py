from typing_extensions import TypedDict, Literal
from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama

# define llm
llm = ChatOllama(model='qwen2.5:3b-instruct', temperature=0)

# state
class State(TypedDict, total=False):
    message: str
    category: Literal['billing', 'technical', 'general']
    reply: str
    
# router logic
def classify_message(text: str) -> str:
    """very simple keyword-based classifier."""
    t = text.lower()
    
    billing_keywords = ["refund", "charged", "payment", "invoice", "bill", "price"]
    tech_keywords = ["error", "bug", "issue", "crash", "not working", "failed"]
    
    if any(k in t for k in billing_keywords):
        return 'billing'
    if any(k in t for k in tech_keywords):
        return 'technical'
    return 'general'

# node
def router_node(state: State):
    """decide which handler should run next."""
    category = classify_message(state["message"])
    return {'category': category}

# handlers - nodes
def handle_billing(state: State):
    prompt = f"""
You are a billing support agent.

User message:
{state['message']}

Respond:
- Be polite and clear
- Mention billing / payments specifically
- Ask for any needed details (like last 4 digits, invoice id), but do NOT invent data.
"""
    msg = llm.invoke(prompt)
    return {'reply': msg.content.strip()}

def handle_technical(state: State):
    prompt = f"""
You are a technical support agent.

User message:
{state['message']}

Respond:
- Acknowledge the issue
- Ask for basic diagnostics (device, OS, steps to reproduce)
- Suggest 1-2 simple troubleshooting steps
"""
    msg = llm.invoke(prompt)
    return {"reply": msg.content.strip()}


def handle_general(state: State):
    prompt = f"""
You are a general customer support agent.

User message:
{state['message']}

Respond:
- Be friendly and helpful
- Answer the question or guide the user
- Keep it short and clear
"""
    msg = llm.invoke(prompt)
    return {"reply": msg.content.strip()}

# decide where to route
def route_decision(state: State):
    """used by LangGraph to pick the next node name."""
    cat = state['category']
    if cat == 'billing':
        return 'handle_billing'
    if cat == 'technical':
        return 'handle_technical'
    return 'handle_general'


# build graph
workflow = StateGraph(State)

workflow.add_node('router_node', router_node)
workflow.add_node("handle_billing", handle_billing)
workflow.add_node("handle_technical", handle_technical)
workflow.add_node("handle_general", handle_general)

# START → router → (one of three handlers) → END
workflow.add_edge(START, 'router_node')

workflow.add_conditional_edges(
    'router_node',
    route_decision,
    {
        'handle_billing': 'handle_billing',
        'handle_technical': 'handle_technical',
        'handle_general': 'handle_general'
    },
)


workflow.add_edge('handle_billing', END)
workflow.add_edge('handle_technical', END)
workflow.add_edge('handle_technical', END)

router_chain = workflow.compile()


#demo
if __name__ == '__main__':
    # 1) Billing-type message
    msg1 = "I was charged twice for my subscription this month. I want a refund."
    s1 = router_chain.invoke({"message": msg1})
    print("\n--- BILLING EXAMPLE ---")
    print("Category:", classify_message(msg1))
    print("Reply:\n", s1["reply"])

    # 2) Technical-type message
    msg2 = "The app crashes every time I try to export a PDF."
    s2 = router_chain.invoke({"message": msg2})
    print("\n--- TECHNICAL EXAMPLE ---")
    print("Category:", classify_message(msg2))
    print("Reply:\n", s2["reply"])

    # 3) General-type message
    msg3 = "Do you offer a student discount on yearly plans?"
    s3 = router_chain.invoke({"message": msg3})
    print("\n--- GENERAL EXAMPLE ---")
    print("Category:", classify_message(msg3))
    print("Reply:\n", s3["reply"])