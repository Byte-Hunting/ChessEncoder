import torch
from torch.utils.data import DataLoader

from dataset import PuzzleTripletDataset
from cnn_encoder import chessCNNEncoder
from loss import TripletLoss

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset = PuzzleTripletDataset('./data/tensors.dat','./data/lichess_clean.parquet')  #dataset loading..
loader = DataLoader(dataset, batch_size=64, shuffle= True)

model = chessCNNEncoder().to(device)
model.train()

criterion = TripletLoss(margin = 0.3)

optimizer = torch.optim.AdamW(model.parameters(), lr= 3e-4) 

#training loop

print("Training starts...")

for epoch in range(10):
    total_loss = 0
    idx = 0
    for anchor, positive, negative in loader:

        anchor = anchor.to(device)
        positive = positive.to(device)
        negative = negative.to(device)


        emb_a = model(anchor)  #forward pass
        emb_p = model(positive)
        emb_n = model(negative)

        loss = criterion(emb_a, emb_p, emb_n)

        # print(idx)
        if idx % 100 == 0:
            print(f"Step {idx}, Loss: {loss.item():.4f}")


        #back prop
        optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        optimizer.step()
        idx+=1

        total_loss += loss.item()

    
    print(f"Epoch {epoch}: Loss = {total_loss/len(loader)}")
        

    


    


    


    

