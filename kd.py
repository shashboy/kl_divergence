"""The probability on entire vocab for large model, we want the small model to give"""
"""KL_Div(Teacher_Probs , Student_Probs)"""

import torch 
import torch.nn.functional as f 
from torch import optim 
from transformers import AutoModelForCausalLM , AutoTokenizer


TEACHER = 'gpt2-medium'

STUDENT = 'gpt2'

DEVICE = 'cpu'

LR = 5e-5

EPOCHS = 2

TEMP = 2

prompts = [

        'The capital of france is',
        'Translate to french - Hello',
        'Once upon a time in a distant land',
        "In machine learning overfitting occurs when ",
        "Python is great for data science because"

]


##In case the pad token is none we use the eos token as the pad 
tok = AutoTokenizer.from_pretrained(STUDENT)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token




##We use the teacher model only for evaluation. 
## All its parameters will be fixed and no gradient will pass 
teacher = AutoModelForCausalLM.from_pretrained(TEACHER).to(DEVICE).eval()
for p in teacher.parameters():
    p.requires_grad_(False)



##The student model is setup. It can train and adam optimiser will be used to train its param.
student = AutoModelForCausalLM.from_pretrained(STUDENT).to(DEVICE).train()
opt = optim.Adam(student.parameters(),lr=LR)


##Higher Temperature is softer class probs
##Lower Temperature is sharper class probs.
def kd_loss(student_logits , teacher_logits , attn_mask , T=2.0):

    ##drops the last time-step as there is nothing to predict against for loss calc

    s = student_logits[:,:-1,:]
    t = teacher_logits[:,:-1,:]


    ##attention mask, shifted for target tokens. 1 for usable and 0 for padding
    m = attn_mask[:,1:].float()

    B,S,V = s.shape()
    s = s.reshape(B*S,V)
    t = t.reshape(B*S,V)
    m = m.reshape(B*S)

    log_p_s = f.log_softmax(s / T , dim = -1)  ##log Prob of student 
    p_t = f.softmax(t/T , dim = -1)  ##Probs of teacher  


    ##loss for will calc out with shape (BS,1)
    kl_per_tok = f.kl_div(log_p_s,p_t,reduction = 'none' ).sum(-1)


    ##Mask out the unwanted tokens
    kd = (kl_per_tok*m).sum() / m.sum().clamp_min(1.0)

    ##Hinton scaling to weed out the temperature for the grads 

    return kd * (T**2)


def encode_batch(texts,max_len=128):

    enc = tok(texts,padding=True,truncation=True,max_length = max_len , return_tensors = 'pt')

    enc_out = {}

    for k in enc:

        v = enc[k]
        enc_out[k] = v.to(DEVICE)

    return enc_out


for epoch in range(1 , EPOCHS+1):

    total = 0.0

    for i in range(0,len(prompts),2):

        batch = prompts[i:i+2]

        enc = encode_batch(batch)


        with torch.no_grad():

            t_out = teacher( input_ids = enc['input_ids'] , attention_mask = enc["attention_mask"]  )
            t_logits = t_out.logits

        s_out = student(input_ids = enc["input_ids"] , attention_mask = enc['attention_mask'])

        s_logits = s_out.logits

        loss = kd_loss(s_logits, t_logits, enc["attention_mask"], T=TEMP)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        total += loss.item()

    print(total)

student.save_pretrained("distilled-student-kd-only")
tok.save_pretrained("distilled-student-kd-only")
print("Saved to distilled-student-kd-only/")



   


























