// Built by tools/build_breeds.py from docs/breed_research/. Edit those, not this file.
// Every breed that occurs in the training data, with the shape numbers the 3D models are built from.
const DOGS = `1|Affenpinscher|90,85,90,90,25,85,1,120,110,45,100,75|prick|sabre|wire|solid|b|2a1a10|0d0d0d|
2|Afghan Hound|130,95,75,120,85,130,3,90,80,135,70,140|drop|curl|long|mask|kf|4a2e18|111111|
3|Airedale Terrier|115,90,95,105,35,110,3,102,85,120,95,75|button|sabre|wire|saddle|b|2b1a0e|0d0d0d|
4|Akbash|118,105,95,112,60,110,4,102,102,102,95,85|drop|curl|double|solid|rf|6b4423|1a1412|f4f1e8
5|Akita|100,110,122,115,20,100,3,120,122,85,120,70|prick|curl|double|mask|r|2e1c10|0d0d0d|
7|American Bulldog|95,100,122,118,35,95,3,118,122,65,130,80|rose|sabre|smooth|bicolor|w|5a3a1e|1a1412|
10|American Staffordshire Terrier|90,92,125,122,45,95,2,117,122,75,120,70|rose|whip|smooth|chest||3a2412|141111|
11|American Water Spaniel|82,108,95,100,30,95,2,98,98,95,95,130|drop|sabre|curly|solid|f|8a6232|3b2418|
14|Australian Cattle Dog/Blue Heeler|95,112,105,105,30,100,2,100,110,90,95,90|prick|brush|double|mask||2e1c10|0d0d0d|
15|Australian Kelpie|108,105,85,102,55,105,2,95,95,98,85,115|prick|brush|short|tanpoints||5a3a1e|111111|
16|Australian Shepherd|100,110,100,102,30,95,2,100,100,95,95,85|semi|bob|double|merle|rf|6f9fc4|151313|
17|Australian Terrier|65,118,90,95,20,105,1,102,90,95,85,80|prick|sabre|wire|tanpoints|kr|3a2414|111111|
18|Basenji|122,82,82,95,75,120,2,95,85,95,80,115|prick|curl|smooth|chest|ww|3a2010|15100e|
19|Basset Hound|48,133,120,125,10,95,2,118,95,115,115,170|long|sabre|smooth|tricolor|w|4a2a14|1a1412|
20|Beagle|82,102,108,108,20,95,2,105,105,90,112,120|long|sabre|short|tricolor||4a2c14|141010|
21|Bearded Collie|90,115,100,100,25,100,3,105,108,90,105,105|drop|sabre|long|bicolor|bf|6b4a2a|1a1412|
23|Bedlington Terrier|118,98,75,115,95,115,2,92,75,115,75,90|drop|whip|curly|solid|kf|5a3a1c|222022|
24|Belgian Shepherd Dog Sheepdog|108,98,90,108,50,115,3,98,90,112,85,110|prick|sabre|long|solid|rf|4a2e18|0a0a0a|
25|Belgian Shepherd Laekenois|110,100,92,105,45,115,3,95,85,120,85,95|prick|sabre|wire|mask|b|3a2410|0e0d0d|
26|Belgian Shepherd Malinois|112,97,88,107,60,112,3,97,90,114,86,115|prick|sabre|short|mask||4a2e18|0d0d0d|
31|Black Labrador Retriever|100,100,100,100,25,100,3,100,100,100,100,100|drop|otter|short|solid||4a2c14|0c0b0b|
32|Black Mouth Cur|105,102,100,105,45,100,3,105,108,90,110,100|drop|sabre|short|mask||6a4420|141010|
36|Bluetick Coonhound|112,103,102,115,45,108,3,100,98,110,110,140|long|sabre|short|spots||4a2a12|111011|
39|Border Collie|98,110,90,102,45,100,2,98,98,100,90,105|semi|brush|double|bicolor|rf|5a3a1c|0e0c0c|
40|Border Terrier|92,95,90,95,30,95,1,102,112,65,115,70|button|sabre|wire|solid|b|35200f|141010|
42|Boston Terrier|92,82,92,102,35,105,1,118,120,42,130,120|bat|screw|smooth|bicolor||2a1a10|0b0a0a|
44|Boxer|112,88,110,130,65,115,3,105,118,55,130,75|drop|whip|smooth|mask|w|3a2210|0e0c0c|
49|Bull Terrier|85,97,118,115,30,108,2,118,88,120,125,85|prick|sabre|smooth|solid||1c120c|121010|
50|Bullmastiff|95,100,130,128,15,90,4,122,125,48,135,80|drop|sabre|short|mask|w|3a2412|0f0c0b|
56|Cattle Dog|92,112,108,108,35,108,2,102,110,92,105,100|prick|brush|double|mask||4a2c16|111111|
58|Cavalier King Charles Spaniel|85,97,92,95,15,92,1,108,105,70,95,145|long|plume|silky|blenheim|f|2b1609|120e0e|
60|Chihuahua|85,102,82,95,35,100,1,130,122,55,80,160|bat|sabre|smooth|solid||2b170c|2a1a14|
61|Chinese Crested Dog|108,90,72,90,60,120,1,98,85,100,75,150|prick|plume|hairless|spots|kf|2a1a14|3a2c2c|
64|Chocolate Labrador Retriever|100,100,100,100,30,100,3,100,100,100,100,100|drop|otter|short|solid||8a6030|3a241a|
65|Chow Chow|88,90,128,118,5,85,3,122,125,65,135,60|prick|curl|double|solid|wr|25140a|111010|
69|Cocker Spaniel|82,93,100,105,25,105,2,108,108,75,110,155|long|sabre|silky|solid|kf|3f2412|141010|
70|Collie|108,110,95,105,35,110,3,92,75,145,70,70|semi|sabre|long|sable|rf|2e1a0c|100d0c|
71|Coonhound|112,104,95,112,45,105,3,102,95,112,105,145|long|sabre|short|tanpoints||4a2a12|121010|
72|Corgi|50,128,108,108,10,95,2,108,105,85,90,125|prick|bob|double|bicolor||3a2210|121010|
75|Dachshund|46,135,95,118,25,105,1,105,85,125,80,130|long|sabre|smooth|solid||2e170b|1a100c|
76|Dalmatian|114,100,92,108,48,112,3,98,95,105,95,85|drop|sabre|smooth|spots||3a2412|151212|
78|Doberman Pinscher|120,92,92,118,75,125,3,95,85,122,90,90|drop|sabre|smooth|tanpoints||3a2010|0c0a0a|
81|Dutch Shepherd|108,102,90,103,45,110,3,96,88,115,86,100|prick|sabre|short|brindle||3a2210|0f0d0d|
82|English Bulldog|62,95,130,130,15,72,2,130,125,35,140,70|rose|screw|smooth|bicolor|ww|2e1b0e|0e0c0c|
83|English Cocker Spaniel|83,93,105,112,20,105,2,104,98,98,115,155|long|sabre|silky|solid|f|4a2a12|2a1c16|
85|English Pointer|118,96,90,120,65,118,3,98,98,110,110,105|drop|whip|smooth|spots||6a4420|4a2a1c|
88|English Springer Spaniel|98,102,102,110,28,105,2,100,95,108,105,135|long|sabre|silky|bicolor|f|4a2a12|4a2618|
93|Field Spaniel|80,118,95,105,25,105,2,100,92,105,95,135|long|sabre|silky|solid|f|4a2a14|2e1a12|
96|Finnish Spitz|102,88,90,98,45,100,2,98,98,88,78,85|prick|curl|double|solid|r|2e1a0c|100d0c|
97|Flat-coated Retriever|108,100,93,105,40,108,3,100,90,112,95,95|drop|sabre|long|solid|f|4a2c16|0a0a0a|
98|Fox Terrier|108,84,85,102,40,110,2,98,75,122,85,70|button|sabre|wire|tricolor|b|2e1c10|0f0d0d|
99|Foxhound|118,102,98,122,45,112,3,103,102,102,112,120|drop|sabre|short|tricolor||5a361a|15100e|
100|French Bulldog|72,85,125,120,20,75,2,128,125,36,140,150|bat|screw|smooth|solid|ww|2e1a0c|121010|
102|German Pinscher|110,92,92,106,55,115,2,95,90,108,85,90|button|sabre|smooth|tanpoints||2e1a0e|140e0c|
103|German Shepherd Dog|102,118,100,108,35,105,3,100,95,118,95,120|prick|sabre|double|saddle||3a2210|0e0d0d|
104|German Shorthaired Pointer|115,98,93,118,60,112,3,98,95,115,105,115|drop|sabre|short|spots||7a5428|4a2c1e|
105|German Spitz|85,84,105,100,10,85,2,100,102,72,82,65|prick|curl|long|solid|rf|2a180b|15100e|
108|Glen of Imaal Terrier|55,125,120,115,15,95,2,115,115,85,115,75|rose|brush|wire|solid|b|4a2c14|111010|
109|Golden Retriever|98,103,105,105,25,100,3,102,103,98,105,95|drop|sabre|long|solid|f|3f250f|171210|
111|Great Dane|135,95,105,122,60,130,4,105,90,108,130,100|drop|sabre|smooth|solid|w|3e2412|111010|
114|Greyhound|140,105,72,133,100,138,3,86,76,145,65,70|rose|whip|smooth|solid||3a2210|141111|
115|Harrier|105,106,100,115,40,105,2,104,100,100,105,115|drop|sabre|short|tricolor||55331a|17110f|
117|Hound|102,105,100,112,40,105,3,100,97,108,108,130|long|sabre|short|tricolor||4a2a12|151110|
119|Husky|106,105,98,105,40,102,3,100,102,95,95,90|prick|brush|double|husky|r|7fb6e8|141212|
122|Irish Setter|122,100,86,115,60,120,3,95,85,118,92,120|long|sabre|silky|solid|f|3a1d0c|241310|8a2f14
123|Irish Terrier|110,96,85,102,45,112,2,98,85,108,85,80|button|sabre|wire|solid|b|3a2010|121010|
125|Irish Wolfhound|140,112,95,130,80,125,4,95,90,130,90,65|rose|whip|wire|solid|b|3a2412|151313|
128|Jack Russell Terrier|82,104,95,100,35,100,1,104,102,85,95,90|button|sabre|smooth|bicolor||3a2210|121010|
129|Jack Russell Terrier (Parson Russell Terrier)|98,90,90,100,35,100,2,100,98,90,95,80|button|sabre|short|bicolor||35200f|100e0e|
130|Japanese Chin|90,86,82,92,30,95,1,122,125,37,120,105|drop|plume|silky|blenheim|rf|1e120a|0e0c0c|
132|Kai Dog|107,95,92,105,50,105,2,100,100,95,85,95|prick|sabre|double|brindle||2a170a|0e0c0c|
139|Kuvasz|110,104,105,114,45,105,4,105,98,105,105,80|drop|sabre|double|solid|rf|4a2c16|0a0a0a|faf8f2
141|Labrador Retriever|100,100,100,100,25,100,3,100,100,100,100,100|drop|otter|short|solid||4a2c14|1a1412|
143|Lancashire Heeler|60,115,98,100,25,100,1,100,100,85,90,105|semi|sabre|short|tanpoints||45260f|0d0b0b|
145|Lhasa Apso|65,118,98,98,5,90,1,105,95,65,95,110|long|curl|long|solid|bf|3a2210|121010|
146|Lowchen|88,98,85,98,30,102,1,112,115,75,100,125|drop|plume|long|solid|rf|2e1a0c|131010|
147|Maltese|75,96,88,90,5,95,1,110,102,60,90,105|long|plume|silky|solid|f|24150c|0e0d0d|f7f5f0
148|Manchester Terrier|102,95,83,108,65,118,2,93,82,115,75,95|button|whip|smooth|tanpoints||251308|0b0909|
150|Mastiff|102,108,130,130,10,92,4,120,125,60,140,75|drop|sabre|short|mask|ww|3a2412|0f0c0b|
152|Miniature Pinscher|110,86,82,100,60,120,1,105,92,92,75,125|prick|sabre|smooth|solid||24140a|140e0c|
307|Mixed Breed|100,102,97,103,35,102,2,103,100,98,98,100|semi|sabre|short|chest||4a2c16|171210|
154|Mountain Dog|95,106,120,118,15,95,4,110,115,92,118,90|drop|brush|long|tricolor|rf|3f250f|0d0c0c|
155|Munsterlander|105,100,95,110,40,105,3,100,95,108,100,115|drop|sabre|long|spots|f|5a3a1c|0c0b0b|
159|Norfolk Terrier|62,108,102,100,10,95,1,108,112,65,110,65|drop|sabre|wire|solid|b|2a170a|0f0d0d|
165|Old English Sheepdog|95,90,125,110,10,95,3,115,118,80,120,80|drop|bob|long|bicolor|brf|4a2e1c|0e0d0d|
167|Papillon|100,95,75,88,40,105,1,98,95,75,70,165|butterfly|plume|silky|bicolor|f|25150b|100d0c|
169|Pekingese|48,105,120,110,10,72,1,125,125,35,135,110|drop|plume|long|mask|wrf|1a0e08|0b0909|
173|Pit Bull Terrier|98,96,115,118,55,102,2,112,115,85,115,75|rose|whip|smooth|chest||6b4a1c|3a211a|
176|Pointer|118,96,90,120,65,118,3,98,98,110,110,105|drop|whip|smooth|spots||6a4420|3a2418|
178|Pomeranian|80,80,108,95,5,80,1,108,100,55,75,55|prick|plume|long|solid|r|25140a|14100e|
179|Poodle|118,88,85,108,65,125,3,100,85,115,80,135|long|pom|curly|solid|k|2e1b0e|111010|
182|Pug|70,88,122,110,2,70,1,128,122,35,135,70|button|screw|smooth|mask|ww|33190a|0c0a0a|
185|Rat Terrier|92,98,93,104,45,104,1,100,98,92,88,115|semi|sabre|smooth|spots||4a2c16|131010|
187|Retriever|104,101,99,106,28,105,3,101,102,106,102,100|drop|otter|short|solid||45280f|17110f|
188|Rhodesian Ridgeback|114,103,100,118,55,115,3,102,102,102,108,105|drop|sabre|short|solid||8a5a22|2a1c16|
189|Rottweiler|100,104,120,118,20,95,3,114,120,82,125,80|drop|sabre|short|tanpoints||3f2410|0c0b0b|
190|Saint Bernard|102,105,130,128,15,95,4,125,125,70,140,100|drop|sabre|double|bicolor|wrf|4a2a14|121010|
192|Samoyed|103,98,108,105,15,95,3,105,108,88,95,80|prick|curl|double|solid|rf|2a180c|131111|f6f3ea
195|Schnauzer|105,88,102,108,40,108,2,105,92,105,115,85|button|sabre|wire|solid|b|3a2414|0e0d0d|
197|Scottish Terrier Scottie|52,115,112,115,2,100,1,115,92,110,105,90|prick|sabre|wire|solid|b|2a1a10|0c0c0c|
199|Setter|110,102,90,115,55,115,3,98,92,112,100,120|long|sabre|silky|spots|f|5a3a1c|111010|
200|Shar Pei|92,90,116,108,15,85,2,120,120,68,140,50|button|curl|short|solid|ww|2b180b|2a2226|
201|Sheep Dog|98,106,105,105,30,100,3,104,105,95,102,95|semi|brush|long|bicolor|rf|5a3a1c|100e0e|
202|Shepherd|104,110,98,105,35,105,3,99,94,112,92,110|prick|sabre|double|saddle||3a2210|100e0e|
203|Shetland Sheepdog Sheltie|95,105,90,100,35,105,1,95,85,110,75,90|semi|brush|long|sable|rf|3a2010|0e0c0c|
204|Shiba Inu|98,90,100,100,35,98,2,105,108,76,92,72|prick|curl|double|sable||2e1a0c|100d0c|
205|Shih Tzu|60,110,105,105,15,92,1,120,120,40,125,130|drop|plume|long|bicolor|bkf|24140a|0d0b0b|
206|Siberian Husky|108,102,100,105,35,100,2,100,102,98,92,90|prick|brush|double|husky|r|7fb4d9|111113|
207|Silky Terrier|70,114,80,92,25,102,1,98,85,90,80,90|prick|sabre|silky|saddle|k|2e1a0c|111010|
210|Smooth Fox Terrier|110,83,83,104,45,112,2,96,75,118,82,68|button|sabre|smooth|bicolor||2e1c10|100e0e|
212|Spaniel|85,104,100,108,25,102,2,104,102,92,102,145|long|sabre|silky|bicolor|f|4a2a14|3a2216|
213|Spitz|92,90,106,102,20,90,2,102,104,82,90,80|prick|curl|double|solid|r|2e1c10|131010|
214|Staffordshire Bull Terrier|82,90,128,120,45,90,2,114,120,70,120,75|rose|whip|smooth|brindle||3e2412|0e0c0c|
215|Standard Poodle|125,90,88,112,60,128,3,98,82,125,78,125|long|sabre|curly|solid|kf|3a2210|121010|
217|Swedish Vallhund|62,122,102,108,25,105,2,100,95,100,90,110|prick|brush|double|sable|r|3e2614|121010|
218|Terrier|88,93,92,98,30,100,2,103,95,95,98,78|button|sabre|wire|saddle|b|2e1c10|100e0e|
224|Toy Fox Terrier|102,85,80,98,50,114,1,110,98,82,80,135|prick|sabre|smooth|tricolor||2a180c|0e0c0c|
227|Weimaraner|128,102,90,120,65,118,3,97,92,115,100,125|long|whip|smooth|solid||b8934a|6b5a56|8d827a
228|Welsh Corgi|52,128,110,112,20,105,2,105,105,92,95,130|prick|bob|double|bicolor|r|3e2412|111010|
231|West Highland White Terrier Westie|65,100,105,102,10,90,1,115,115,65,105,60|prick|sabre|wire|solid|b|24150b|0c0c0c|f6f4ee
232|Wheaten Terrier|102,90,98,104,30,104,2,108,102,98,112,85|button|sabre|silky|solid|bk|4a2c14|0c0a0a|
233|Whippet|130,100,70,125,97,125,2,88,76,132,66,75|rose|whip|smooth|bicolor||3a2210|151111|
234|White German Shepherd|102,115,100,110,40,110,3,100,98,112,95,125|prick|brush|double|solid|r|4a2c16|141111|
237|Wirehaired Terrier|90,96,95,100,28,100,2,104,98,100,105,82|button|sabre|wire|saddle|b|2e1c10|100e0e|
239|Yellow Labrador Retriever|100,100,100,100,30,100,3,100,100,100,100,100|drop|otter|short|solid||4a2a12|1c1412|
240|Yorkshire Terrier Yorkie|72,88,78,90,15,95,1,102,92,65,80,90|prick|sabre|silky|saddle|kf|2a180c|0e0d0d|`;
const CATS = `241|Abyssinian|115,105,85,2,110,97,95,90,130|modwedge|large|normal|short|ticked||b59a2e|b5564a|
242|American Curl|100,105,95,2,100,100,100,95,110|modwedge|curl|plume|medium|tabby||c2a13a|c07870|
243|American Shorthair|98,100,112,3,100,110,92,115,100|round|prick|normal|short|classic||c9962c|b5665a|
244|American Wirehair|98,100,105,2,100,106,90,115,100|round|prick|normal|wire|tabby||c9962c|b86a5e|
245|Applehead Siamese|100,102,102,2,100,104,95,105,112|round|large|normal|short|point||4a7fd0|4a342c|
246|Balinese|120,118,77,2,125,90,128,80,140|longwedge|large|plume|medium|point||3566c8|5a3c34|
247|Bengal|110,112,105,3,108,100,102,100,85|modwedge|prick|normal|short|rosette||8a9a3a|b5564a|
248|Birman|92,105,108,3,98,108,85,110,95|modwedge|prick|plume|long|mitted|r|3a6fc4|6a4a42|
249|Bobtail|105,95,112,3,95,108,100,110,105|modwedge|tufted|bob|medium|mackerel||b8942e|a86a5c|
250|Bombay|100,100,103,2,100,105,82,105,102|round|prick|normal|short|solid||d08a22|141112|121011
251|British Shorthair|85,92,128,3,78,122,70,132,82|round|prick|normal|plush|solid||d0812a|6a6e7a|
252|Burmese|97,93,112,2,95,112,72,110,98|round|wide|normal|short|solid||d6a42a|3d2a22|
253|Burmilla|100,100,100,2,100,106,80,102,110|round|large|normal|short|silver||5f9a4a|b0503f|
254|Calico|100,100,100,2,100,100,95,100,100|modwedge|prick|normal|short|calico||c7a232|d48a80|
256|Chartreux|92,97,120,3,85,116,85,125,95|modwedge|prick|normal|plush|solid||d27a1e|626876|77808c
257|Chausie|130,115,92,3,115,98,105,90,140|modwedge|tufted|short|short|ticked||c3a02c|7a4a3c|
260|Cymric|95,82,120,2,85,114,85,122,98|round|wide|none|long|tabby|r|c49a2c|b86a60|
262|Dilute Calico|100,100,100,2,100,100,95,100,100|modwedge|prick|normal|short|calico||bda03c|c99690|
263|Dilute Tortoiseshell|100,100,100,2,100,100,95,100,100|modwedge|prick|normal|short|tortie||bda03c|8a7a80|
264|Domestic Long Hair|100,100,100,2,100,100,95,100,100|modwedge|prick|plume|long|tabby|r|b3a03a|bd7a70|
265|Domestic Medium Hair|100,100,100,2,100,100,95,100,100|modwedge|prick|normal|medium|tabby||b3a03a|bd7a70|
266|Domestic Short Hair|100,100,100,2,100,100,100,100,100|modwedge|prick|normal|short|mackerel||b3a03a|bd7a70|
267|Egyptian Mau|112,105,93,2,102,98,100,92,120|modwedge|large|normal|short|spotted||9fbf4a|b5604f|
268|Exotic Shorthair|80,85,130,2,72,124,37,130,65|flat|small|short|plush|tabby||d07a1c|d08078|
269|Extra-Toes Cat (Hemingway Polydactyl)|100,100,105,2,100,102,95,105,100|modwedge|prick|normal|short|tabby|t|b3a03a|bd7a70|
270|Havana|108,100,95,2,108,95,112,85,128|modwedge|large|normal|short|solid||6fae3c|a8615c|5a3426
271|Himalayan|75,85,128,3,72,124,38,130,65|flat|small|plume|long|point|r|3b6fcc|5a4038|
272|Japanese Bobtail|115,102,90,2,105,98,108,88,120|modwedge|large|bob|medium|calico||c9a02c|d8908a|
273|Javanese|120,118,76,2,125,89,128,80,142|longwedge|large|plume|medium|point||3566c8|b06a5c|
274|Korat|96,95,105,2,97,112,88,98,125|modwedge|large|normal|short|solid||7cb342|5e6674|6f7a89
276|Maine Coon|108,130,122,4,105,108,112,115,135|modwedge|tufted|plume|long|mackerel|r|b59a30|a8665a|
277|Manx|95,82,120,2,85,114,85,122,98|round|wide|none|short|tabby||c49a2c|b86a60|
278|Munchkin|55,110,100,1,95,100,95,100,105|modwedge|prick|normal|short|tabby||b59c34|bd766a|
279|Nebelung|108,110,90,2,110,96,102,90,130|modwedge|large|plume|medium|solid|r|6aa83e|5c6370|6e7887
280|Norwegian Forest Cat|112,115,120,4,100,105,112,100,120|wedge|tufted|plume|long|mackerel|r|93a53c|c27a70|
281|Ocicat|105,118,110,3,105,102,108,100,118|modwedge|large|normal|short|spotted||c0a030|b0685a|
282|Oriental Long Hair|120,118,76,2,125,86,130,80,148|longwedge|large|plume|medium|solid||5faa3c|2a2020|
283|Oriental Short Hair|124,120,75,2,130,84,130,80,150|longwedge|large|whip|short|solid||5faa3c|241a1a|
284|Oriental Tabby|124,120,75,2,130,84,130,80,150|longwedge|large|whip|short|tabby||6aaa3c|b0665a|
285|Persian|75,84,130,3,70,125,35,135,60|flat|small|plume|long|solid|r|c8741c|d8928a|
286|Pixie-Bob|110,105,118,3,95,110,105,115,105|modwedge|tufted|bob|medium|spotted||a8902e|96584a|
287|Ragamuffin|92,115,125,4,90,114,82,120,95|modwedge|prick|plume|long|van|r|c4932c|c8847a|
288|Ragdoll|98,125,115,4,100,108,95,108,105|modwedge|prick|plume|long|mitted|r|2f62d0|b8807c|
289|Russian Blue|112,105,90,2,110,100,95,92,130|wedge|large|normal|plush|solid||36b04a|6a6470|6b7787
290|Scottish Fold|92,96,112,2,82,120,75,122,70|round|fold|normal|short|solid||c9861e|b87870|
291|Selkirk Rex|95,100,118,3,90,118,70,125,92|round|prick|normal|curly|solid|r|c98a24|cc8a80|
292|Siamese|122,120,76,2,130,85,130,80,148|longwedge|large|whip|short|point||2f66cc|4a302a|
293|Siberian|100,108,125,3,90,115,92,118,110|modwedge|wide|plume|long|mackerel|r|a8a23a|b0685c|
294|Silver|100,100,100,2,100,100,95,100,100|modwedge|prick|normal|short|silver||7fa04a|b0655c|
295|Singapura|98,90,92,1,100,102,82,95,135|round|large|normal|short|ticked||9a9a2e|c4706a|
296|Snowshoe|105,112,100,3,105,100,105,98,112|modwedge|large|normal|short|mitted||3a70c8|b47c76|
297|Somali|112,105,90,2,108,99,96,92,130|modwedge|large|plume|medium|ticked|r|b0a034|b5564a|
298|Sphynx (hairless cat)|112,102,98,2,115,95,100,85,150|wedge|large|whip|hairless|solid||6a9a6a|c48478|
299|Tabby|100,100,100,2,100,100,95,100,100|modwedge|prick|normal|short|tabby||b3a03a|bd7a70|
300|Tiger|100,100,100,2,100,100,100,100,100|modwedge|prick|normal|short|mackerel||c29a2a|c4746a|
301|Tonkinese|108,105,98,2,108,96,108,90,120|modwedge|large|normal|short|point||3fbfbf|7a5a50|
302|Torbie|100,100,100,2,100,100,95,100,100|modwedge|prick|normal|short|tortie||b8982e|b0685c|
303|Tortoiseshell|100,100,100,2,100,100,95,100,100|modwedge|prick|normal|short|tortie||c29a2a|5a3a34|
304|Turkish Angora|118,108,82,2,115,93,108,83,135|wedge|large|plume|medium|solid|r|6fa8c8|e0a09a|
305|Turkish Van|102,115,115,3,100,106,102,102,115|modwedge|large|plume|medium|van|r|c89a30|e0968c|
306|Tuxedo|100,100,100,2,100,100,95,100,100|modwedge|prick|normal|short|tuxedo||a8b038|2a2222|`;

const NUMBERS = [, 'leg,body,girth,chest,tuck,neck,size,head,skull,muzzle,muzzleW,earSize', 'leg,body,girth,size,neck,skull,muzzle,cheek,earSize'];
const WORDS = [, 'ear,tail,coat,pattern', 'head,ear,tail,coat,pattern'];

const parse = (text, type) => new Map(text.split('\n').map((row) => {
	const [id, name, numbers, ...rest] = row.split('|');
	const keys = WORDS[type].split(',');
	const spec = { id: Number(id), name };
	numbers.split(',').forEach((v, i) => { const key = NUMBERS[type].split(',')[i]; spec[key] = key === 'size' ? Number(v) : v / 100; });
	keys.forEach((key, i) => { spec[key] = rest[i]; });
	const [flags, eye, nose, coat] = rest.slice(keys.length);
	Object.assign(spec, {
		wrinkle: flags.split('w').length - 1, beard: flags.includes('b'), topknot: flags.includes('k'),
		ruff: flags.includes('r'), feather: flags.includes('f'), polydactyl: flags.includes('t'), eye: `#${eye}`, nose: `#${nose}`, fixed: coat ? `#${coat}` : '',
	});
	return [name, spec];
}));

const TABLES = [, parse(DOGS, 1), parse(CATS, 2)];
const COMMON = [, 'Mixed Breed', 'Domestic Short Hair'];

// 'Other breed' stays for drafts and links made before every breed was listed.
export const breedList = (type) => [...TABLES[type].values(), { id: 999, name: 'Other breed' }]
	.map((s) => ({ BreedID: s.id, Type: type, BreedName: s.name }));
/** The named breed, or the everyday animal of that kind when the name is not listed. */
export const breedSpec = (name, type) => TABLES[type].get(name) || TABLES[type].get(COMMON[type]);

/** Blend primary breed (55%) with an optional secondary breed (45%) so Breed2 visibly shapes mixed pets. */
export function blendBreedSpec(name1, name2, type) {
	const a = breedSpec(name1, type);
	if (!name2 || name2 === name1 || /None|Mixed Breed|Other breed/i.test(name2) || !TABLES[type].has(name2)) return a;
	const b = TABLES[type].get(name2);
	const out = { ...a };
	for (const k of NUMBERS[type].split(',')) {
		if (k === 'size') out[k] = Math.round(a[k] * 0.55 + b[k] * 0.45);
		else if (typeof a[k] === 'number' && typeof b[k] === 'number') out[k] = a[k] * 0.55 + b[k] * 0.45;
	}
	// Visibly blend distinctive secondary coat, ear, tail and crown traits into the hybrid.
	if (['curly', 'wire', 'long', 'silky', 'hairless'].includes(b.coat) && ['short', 'smooth', 'double'].includes(a.coat)) out.coat = b.coat;
	if (['curl', 'fold', 'tufted'].includes(b.ear)) out.ear = b.ear;
	else if (a.ear === 'prick' && ['long', 'drop', 'button', 'rose'].includes(b.ear)) out.ear = 'semi';
	else if (['long', 'drop'].includes(a.ear) && ['prick', 'bat', 'butterfly'].includes(b.ear)) out.ear = 'semi';
	if (['none', 'pom', 'plume', 'curl'].includes(b.tail)) out.tail = b.tail;
	else if (b.tail === 'bob' && ['normal', 'sabre'].includes(a.tail)) out.tail = 'bob';
	out.ruff = a.ruff || b.ruff;
	out.feather = a.feather || b.feather;
	out.beard = a.beard || b.beard;
	out.topknot = a.topknot || b.topknot;
	out.wrinkle = Math.max(a.wrinkle || 0, b.wrinkle || 0);
	out.polydactyl = a.polydactyl || b.polydactyl;
	return out;
}
