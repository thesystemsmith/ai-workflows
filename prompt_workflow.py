from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from IPython.display import Image, display

#model
from langchain_ollama import ChatOllama
llm = ChatOllama(model = 'qwen2.5:3b-instruct', temperature = 0)

#graph state
class State(TypedDict):
    context: str #email situation
    draft: str #first draft
    refined: str #tone adjusted
    final: str #polished msg
    
#nodes (functions)
#base creation
def draft_email(state: State):
    prompt = f"""
You are an expert business writer.
Write a concise, professional email based on this context:

context: 
{state['context']}

Constraints:
- Professional and clear
- 120-180 words
- Include a subject line
- Avoid slang and exclamation marks
"""

    msg = llm.invoke(prompt)
    return {'draft': msg.content}

#intermediate step
def check_tone(state: State):
    """Gate: quick rule-based tone check (no LLM) -> returns 'Pass' or 'Fail'."""
    text = state['draft']
    # Simple heuristics: if it looks harsh/urgent/sloppy, ask for refinement
    red_flags = ["ASAP", "immediately", "urgent", "!!!", "all caps", "kindly do", "asap"]
    has_exclaim = '!' in text
    has_red_flags = any(flag in text for flag in red_flags)
    too_long = len(text.split()) > 200
    
    if has_exclaim or has_red_flags or too_long:
        return 'fail'
    return 'pass'

#triggered if needed
def refine_tone(state: State):
    """LLM call: soften/clarify tone without losing clarity."""
    prompt = f"""
You are a corporate communications editor.
Refine the tone of the email to be calm, respectful, and clear.
- Remove any exclamation marks or urgency words
- Keep it concise (100-160 words)
- Keep the subject line
- Keep facts intact

Email draft:
{state['draft']}
"""

    msg = llm.invoke(prompt)
    return {'refined': msg.content}


#tuned response
def polish_email(state: State):
    """LLM call: final micro-edits, formatting, and clarity."""
    base = state.get('refined') or state['draft']
    prompt = f"""
You are a meticulous copy editor.
Polish the following email:
- Trim repetition
- Improve formatting (Subject line on top)
- Ensure actionable next steps are explicit
- Keep it professional and friendly
- 90-150 words

Email text:
{base}
"""

    msg = llm.invoke(prompt)
    return {'final': msg.content}

#building the workglow graph
workflow = StateGraph(State)

#add nodes
workflow.add_node('draft_email', draft_email)
workflow.add_node('refine_tone', refine_tone)
workflow.add_node('polish_email', polish_email)

#add edges
workflow.add_edge(START, 'draft_email')
workflow.add_conditional_edges(
    'draft_email', check_tone, {
        'pass': 'polish_email',
        'fail': 'refine_tone'
    }
)
workflow.add_edge('refine_tone', 'polish_email')
workflow.add_edge('polish_email', END)

#compile graph
chain = workflow.compile()

#visualise
try:
    display(Image(chain.get_graph().draw_mermaid_png()))
except:
    pass

#usage
if __name__ == '__main__':
    input_context = """
- Recipient: Priya (Product Manager)
- Topic: Requesting data on the last 30 days of signups segmented by platform (iOS, Android, Web)
- Need: CSV attachment by Thursday EOD; if not possible, a dashboard link is fine
- Tone: professional, calm, appreciative; no exclamation marks
"""

    state = chain.invoke({'context': input_context})
    
    print("\n=== Initial Draft ===")
    print(state.get("draft", "").strip())
    print("\n--- --- ---\n")
    
    if 'refined' in state:
        print("=== Refined (Tone-Adjusted) ===")
        print(state["refined"].strip())
        print("\n--- --- ---\n")
        
    print("=== Final Polished Email ===")
    print(state["final"].strip())