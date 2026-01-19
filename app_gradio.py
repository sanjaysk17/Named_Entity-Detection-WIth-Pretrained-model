import gradio as gr
from transformers import AutoTokenizer, AutoModelForTokenClassification
from transformers import pipeline

# Load pretrained model and tokenizer
model_name = "dslim/bert-base-NER"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForTokenClassification.from_pretrained(model_name)
nlp = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")

# Prediction function
def ner_extract(text):
    results = nlp(text)
    highlighted = []
    last_end = 0

    for ent in results:
        word = ent["word"]
        label = ent["entity_group"]
        highlighted.append((word, label))

    # if no entities found, still return text
    if not highlighted:
        highlighted.append((text, None))
    
    return highlighted

# Gradio UI
interface = gr.Interface(
    fn=ner_extract,
    inputs=gr.Textbox(label="Enter text for Named Entity Recognition"),
    outputs=gr.HighlightedText(label="Detected Entities"),
    title="🧠 BERT Named Entity Recognition (NER)",
    description="Extract entities like PERSON, ORGANIZATION, LOCATION using pretrained BERT (dslim/bert-base-NER)."
)

interface.launch()
