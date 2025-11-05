import os
from flask import Flask, render_template, request
from typing import TypedDict, List
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv


load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

app = Flask(__name__)

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7,api_key=OPENAI_API_KEY)

class TaskState(TypedDict):
    text: str
    generated_suggestions: List[str]
    summarized_suggestions: str


def suggestions(state: TaskState) -> TaskState:
    prompt = f"Break down this task into exactly 3 subtasks:\nTask: {state['text']}\nSubtasks:"
    response = llm.invoke(prompt)

    subtasks = []
    response_text = response.content
    for line in response_text.split("\n"):
        line = line.strip()
        if line and any(line.startswith(prefix) for prefix in ['1.', '2.', '3.', '-']):
            clean_line = line.split('.', 1)[-1].strip() if '.' in line else line.lstrip('-').strip()
            if clean_line:
                subtasks.append(clean_line)

    while len(subtasks) < 3:
        subtasks.append("Additional step needed")

    return {"generated_suggestions": subtasks}


def summarize_suggestions(state: TaskState) -> TaskState:
    prompt = f"Summarize these subtasks briefly make it less than 20 words:\n{subtasks_to_text(state['generated_suggestions'])}"
    response = llm.invoke(prompt)
    return {"summarized_suggestions": response.content}


def subtasks_to_text(subtasks: List[str]) -> str:
    return "\n".join([f"- {t}" for t in subtasks])


graph = StateGraph(TaskState)
graph.add_node("generate_suggestions", suggestions)
graph.add_node("summarize_suggestions", summarize_suggestions)
graph.add_edge(START, "generate_suggestions")
graph.add_edge("generate_suggestions", "summarize_suggestions")
graph.add_edge("summarize_suggestions", END)
compiled_graph = graph.compile()


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        user_text = request.form["text"]
        result = compiled_graph.invoke({"text": user_text})
    return render_template("index.html", result=result)


if __name__ == "__main__":
    app.run(debug=True)
