# pip install -U langchain langchain-core langgraph langchain-ollama typing_extensions
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama

#define llm
llm = ChatOllama(model="qwen2.5:3b-instruct", temperature=0)

#state
class State(TypedDict, total = False):
    topic: str
    tweet1: str
    tweet2: str
    best_tweet: str
    tags1: str
    tags2: str
    best_tags: str
    final_tweet: str
    
    
# helpers - simple voting
def shorter_is_better(a: str, b: str):
    return a if len(a) <= len(b) else b


# nodes: section 1 - tweet text
def tweet_variant_1(state: State):
    msg = llm.invoke(
         f"Write a single tweet about '{state['topic']}' in a friendly tone. "
        "Max 220 characters. No hashtags."
    )
    return {'tweet1': msg.content.strip()}

def tweet_variant_2(state: State):
    msg = llm.invoke(
        f"Write a single tweet about '{state['topic']}' in a more serious tone. "
        "Max 220 characters. No hashtags."
    )
    return {'tweet2': msg.content.strip()}

def pick_best_tweet(state: State):
    best = shorter_is_better(state['tweet1'], state['tweet2'])
    return {'best_tweet': best}


# nodes: section 2 - hashtags
def tags_variant_1(state: State):
    msg = llm.invoke(
        f"Suggest 3 short hashtags for a tweet about '{state['topic']}'. "
        "Return them in one line, space-separated."
    )
    return {"tags1": msg.content.strip()}

def tags_variant_2(state: State):
    msg = llm.invoke(
        f"Suggest 3 different short hashtags for a tweet about '{state['topic']}'. "
        "Return them in one line, space-separated."
    )
    return {"tags2": msg.content.strip()} 

def pick_best_tags(state: State):
    best = shorter_is_better(state["tags1"], state["tags2"])
    return {"best_tags": best}


# final node - combine
def assemble_tweet(state: State):
    final = f"{state['best_tweet']}\n\n{state['best_tags']}"
    return {'final_tweet': final}
    
    
# build graph
wf = StateGraph(State) #wf - work flow
wf.add_node('tweet_variant_1', tweet_variant_1)
wf.add_node('tweet_variant_2', tweet_variant_2)
wf.add_node('pick_best_tweet', pick_best_tweet)

wf.add_node("tags_variant_1", tags_variant_1)
wf.add_node("tags_variant_2", tags_variant_2)
wf.add_node("pick_best_tags", pick_best_tags)

wf.add_node("assemble_tweet", assemble_tweet)

# START → (four generators in parallel) → voting → assemble → END
wf.add_edge(START, "tweet_variant_1")
wf.add_edge(START, "tweet_variant_2")
wf.add_edge(START, "tags_variant_1")
wf.add_edge(START, "tags_variant_2")

wf.add_edge("tweet_variant_1", "pick_best_tweet")
wf.add_edge("tweet_variant_2", "pick_best_tweet")

wf.add_edge("tags_variant_1", "pick_best_tags")
wf.add_edge("tags_variant_2", "pick_best_tags")

wf.add_edge("pick_best_tweet", "assemble_tweet")
wf.add_edge("pick_best_tags", "assemble_tweet")
wf.add_edge("assemble_tweet", END)

chain = wf.compile()

if __name__== '__main__':
    topic = 'using ai agents to save dev time'
    result = chain.invoke({
        'topic': topic
    })
    
    print('--- final tweet --- \n')
    print(result['final_tweet'], assemble_tweet)
    
