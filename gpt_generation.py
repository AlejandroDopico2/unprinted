from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

from config import GPT2_PATH, MAX_LEN, TEMPERATURE

tokenizer = AutoTokenizer.from_pretrained(GPT2_PATH)
model = AutoModelForCausalLM.from_pretrained(GPT2_PATH)

eos_token_id = tokenizer.convert_tokens_to_ids("<END>")

generator = pipeline("text-generation", model=model, tokenizer=tokenizer)

prompt = "<START> <NAME> "

cards_number = 10

generated = generator(
    prompt,
    max_length=MAX_LEN,
    truncation=True,
    temperature=TEMPERATURE,
    top_k=50,
    top_p=0.95,
    do_sample=True,
    num_return_sequences=cards_number,
    pad_token_id=tokenizer.eos_token_id,
    eos_token_id=eos_token_id,
)

print("=== Carta Generada ===")
for i in range(cards_number):
    print(generated[i]["generated_text"])
