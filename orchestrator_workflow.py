from typing import List, Annotated
import operator

from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.constants import Send
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

# define llm
llm = ChatOllama(model='qwen2.5:3b-instruct', temperature=0)

# graph state
class State(TypedDict):
    email: str
    questions: List[str]
    answers: Annotated[
        List[str], operator.add
    ]
    final_reply: str
    
class WorkerState(TypedDict):
    question: str
    answers: Annotated[List[str], operator.add]
    

# orchestrator node
def orchestrator(state: State):
    '''find individual questions inside the email'''
    
    text = state['email'].strip()
    
    # naive question splitter: split on ?
    raw_parts = text.split('?')
    questions: List[str] = []
    
    for part in raw_parts:
        q = part.strip()
        if not q:
            continue
        # re attach the ?
        full_q = q + '?'
        # only keep things that look like questions
        if len(full_q.split()) >= 3:
            questions.append(full_q)
            
    # if no question detected, treat entire email as question
    if not questions:
        questions = [text]
        
    return {'questions': questions}


# worker node
def answer_question(state: WorkerState):
    '''answer one questoin consisely'''
    q = state['question']
    
    msg = llm.invoke(
        [
            SystemMessage(
                content=(
                    'You are a helpful support agent. '
                    'Answer the question briefly and clearly.'
                )
            ),
            HumanMessage(content=q)
        ]
    )
    
    answer = msg.content.strip()
    # each worker appends one answer to the shared list
    return {'answers': [answer]}


# synthesizer node
def synthesizer(state: State):
    '''combine all q/a pairs into one reply'''
    
    questions = state['questions']
    answers = state['answers']
    
    lines: List[str] = []
    lines.append('Thanks for your questions. Here are the answers:\n')
    
    for i, (q, a) in enumerate(zip(questions, answers), start=1):
        lines.append(f'{i}. Question: {q}')
        lines.append(f'   Answer: {a}\n')

    final = '\n'.join(lines).strip()
    return {'final_reply': final}


# assigning workers dynamically 
def assign_workers(state: State):
    '''Create one worker per question.'''
    sends = []
    for q in state['questions']:
        sends.append(Send('answer_question', {'question': q}))
    return sends


# build graph
builder = StateGraph(State)

builder.add_node('orchestrator', orchestrator)
builder.add_node('answer_question', answer_question)
builder.add_node('synthesizer', synthesizer)

builder.add_edge(START, 'orchestrator')

builder.add_conditional_edges(
    'orchestrator',
    assign_workers,
    ['answer_question'],   # all Sends go to this worker node
)

builder.add_edge('answer_question', 'synthesizer')
builder.add_edge('synthesizer', END)

orchestrator_worker = builder.compile()


# demo
if __name__ == '__main__':
    email = '''
Hi team,

I had a few questions:

1) Do you offer a student discount on the annual plan?
2) How can I export my data if I decide to cancel later?
3) Is there a way to enable two-factor authentication on my account?

Thanks!
'''

    state = orchestrator_worker.invoke({'email': email})

    print('\n=== FINAL REPLY ===\n')
    print(state['final_reply'])
