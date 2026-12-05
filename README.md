# Development of a Named Entity Recognition (NER) Prototype Using a Fine-Tuned BART Model and Gradio Framework

## AIM:
To design and develop a prototype application for Named Entity Recognition (NER) by leveraging a fine-tuned BART model and deploying the application using the Gradio framework for user interaction and evaluation.

## PROBLEM STATEMENT:
Identifying named entities such as people, organizations, locations, and miscellaneous entities from large amounts of text manually is time-consuming. The objective is to develop an intelligent Named Entity Recognition prototype using a fine-tuned BART (Bidirectional and Auto-Regressive Transformers) model.

The system uses the CoNLL-2003 dataset for training and converts named entity labels into a text-generation format. The BART model is fine-tuned using Low-Rank Adaptation (LoRA) and deployed through a Gradio interface, allowing users to enter sentences and view the extracted named entities.

## DESIGN STEPS:

### STEP 1: Import Libraries and Load the BART Model

- Import the required Python libraries, including PyTorch, Transformers, Datasets, PEFT, and Gradio.
- Load the pretrained `facebook/bart-base` model and its tokenizer.
- Load the CoNLL-2003 dataset using the Hugging Face Datasets library.
- Identify the available Named Entity Recognition labels.

### STEP 2: Dataset Preparation and Model Fine-Tuning

- Extract sentences and their corresponding BIO-format NER labels from the CoNLL-2003 dataset.
- Convert the BIO labels into a text-generation format.
- Prepare input sentences using the prompt "Extract named entities:".
- Tokenize the input sentences and target entity text.
- Apply LoRA (Low-Rank Adaptation) to fine-tune the BART model efficiently.
- Train the model using the prepared dataset.
- Save the fine-tuned model and tokenizer.

### STEP 3: Gradio Application Development and Deployment

- Define a prediction function to accept user-entered sentences.
- Pass the input sentence to the fine-tuned BART model.
- Generate the predicted named entities using the model's text-generation capability.
- Decode the generated output into readable text.
- Create an interactive Gradio interface with a textbox for input and an output textbox for displaying extracted entities.
- Launch the application and test it using sample sentences.

## PROGRAM:

```python
import torch
import gradio as gr
from transformers import BartTokenizer, BartForConditionalGeneration

# Load the fine-tuned BART model
MODEL_PATH = "./bart_ner_final"

tokenizer = BartTokenizer.from_pretrained(MODEL_PATH)

model = BartForConditionalGeneration.from_pretrained(
    "facebook/bart-base"
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model.to(device)

# Named Entity Recognition prediction function
def predict_ner(sentence):

    if not sentence.strip():
        return "Please enter a sentence."

    prompt = "Extract named entities: " + sentence.strip()

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=128
    ).to(device)

    model.eval()

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=64,
            num_beams=4
        )

    result = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    return result


# Create Gradio interface
demo = gr.Interface(
    fn=predict_ner,

    inputs=gr.Textbox(
        lines=3,
        label="Enter a sentence",
        placeholder="Example: Apple is a technology company."
    ),

    outputs=gr.Textbox(
        label="Extracted Named Entities"
    ),

    title="BART-Based Named Entity Recognition System",

    description="Extract named entities using a fine-tuned BART model."
)

# Launch application
demo.launch()
```



## OUTPUT:

**Sample Input:**

```text
Apple is a technology company.
```

**Expected Output:**

```text
Apple (ORG)
```

<img width="1387" height="634" alt="image" src="https://github.com/user-attachments/assets/f7a2f2a2-9e7c-48fe-b1cf-168a76f330d3" />


The Gradio application displays an input textbox where users can enter sentences and an output textbox where the model displays its generated entity predictions.

The prototype was trained using the CoNLL-2003 dataset. The initial training used 100 examples, followed by additional training on 1,000 examples using LoRA. The training loss decreased during the training process.


## RESULT:

Thus, a prototype Named Entity Recognition system using a fine-tuned BART model and the Gradio framework was developed and deployed successfully. The application accepts user input and generates named entity predictions. The prototype demonstrates the integration of transformer-based text generation, parameter-efficient fine-tuning using LoRA, and an interactive Gradio interface.
