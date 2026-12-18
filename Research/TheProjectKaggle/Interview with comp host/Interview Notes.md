s

provincial, merchantile class, not the capital



no religious, kings, its all commerce and such.
but other cuneiform records have those


overfitting is a big problem for this dataset.




students are 
taking stock of whats done there,

future apply it tother dialects of akkadian, and extend it to them.




idioms are hard to translate
ex: "sack"s are a joint stock agreement


have a project on akk turk akk en   


had a project on root etymol of akkadian


lexemes are tenses



website for lexems

also
leipzig akkadian dictionary


chicago assyrian dictionary is a main standard in pdf.


AHw in german is also.



things become allusions or metaphors from dialect to dialect and over thousands of years.
carrying pole as financial and such.



CDLI


provienience and period can be used to approximate dialect.



lexeme annotation could be a thing to do
tis in universaldependencies

conllu format is a standard for computational linguistics
can use to build a spacy model
spacy is a website .io

long-tail low resource requires more work on lexeme disambiguation (bank, bank)]





word sense is fuzzy without context thats a big problem of current assyrian knowledge


linguistic annotation allows for evaluating quality of translation.

models can obscure quality of translations by making it sound correct even if word choice and such are mistaken.

idiomatic uses of words are another big problem in translations.

lexeme and grammatical features can help solve these issues. these are available online in the resources mentioned above.

wikidata has sense
"senses" of a word


they're gonna do MCP on wikiata.



some lexemes only exist in a lexeme list written by academics of old akkad civs to teach.

writing was to allow planning prevent famine. mass starvation.

so they are obsessed with prediction in antiquity.
livestock, grain, commodities. counting.


most text we have reflects this administrative imperitive.



these merchants accumulating wealth is how their first empires formed.
tin->silver in turkey
turkey wanted bronze which needs tin.

900 is when became true empire. but even before, middle assyrians in amarno letters have wealth.


these texts happen in turkey. in this provincial demographic "middle class".
kings and princes were among them. they were trading in this trade.


royale propoganda also existed but not as interesting.


other people were attracted to this place to do their lawsuits and such.

hittites were a local pop in turkey, get stuff from them around 1500 bc.


some people, locals, weren't formally trained to write properly and have remaining texts mixed in.

hittites have a different style and scribal school.



its a localized place so it gets left out, but its also a deep well of info.



assyrians and bablyons were brother languages. but babbll got influenced by extinct sumerian more than assyr.

spacy.io models

en_core_web_*
^ seperate models for legaleze (lg), medical(md), general, etc.
^ assyrian doesnt have this in their corpus. but its useful for english!!!

akkadian machine tranlsation frank ??? did a transformer before AI on this problem. frank A krueger. not super scientific but did.

aicuneiform.com

https://aicuneiform.com/

has one big model for everything so the model has issues there. it struggles with keeping the proper prose. It might be priestly in the wrong context.

Gelb was super cool.

https://aicuneiform.com/old-assyrian/ 
example 2:
low resource words can cause lack of convergence in the model and then show up symptomatically as hallucinations and repititions of weird words.

this used a T5.


tokenization is an issue, especially in low resource, and syllabic languages.
in contrast, EN and other IndoEuro has stems instead.
but other simmitic languages do NOT have stems.

people used Byt5 to get around this.

transformer isnt under NMT



kaggle comp they chose this dialect so that they wouldn't get people trying to get one size fits all approach (lg, md etc.)

a lot of the synthetic text gen people did didn't seem that authentic from his perspective.


for 1 time use words in that dialect, you could look accross to other words, look at etymology, etc. to try to make synthetic texts of low frequency words. because there isnt enough info to guess.

mostly etym has been studying in akkadian for just verbs since they are complicated.

but borrowed words may not be the same full meaning.

lexicographers do this.
lexicons do this. let you flesh out the meaning of a very specific word.


hopoxogomina= word that has only been found once.


hebrew and aramaic are based on just a few texts?

plants and manufacture methods are missing information and cannot figure out.
recipes too.


hebrew basically only wrote for holy text?


but cuneiform spread to people in general more. since the tools/medium are easier. but paper and quill and ink is way expensive.


3d models of tablets exist u can print them up!

3d scans in germany got a big one.


his OCR project
(itll be the next kaggle)
word seg is doable
sentence segmentation is hard
adding translat onto sentence is harddddd

none of its solved its all bad.
AI)you're not stealing anybody's jobs by focusing on akkadian, sanskrit, etc. low resources languages which have a lot of text.


ACL likes cuneiform.

research question and techniques dictates who my very specific audience is.

if my thesis is replication and "building a better mousetrap"

people would overfit even at the end of the competition.

more data more data. more data is the solution.


there are at least 2000 more transliterated but untranslated texts

and there are even more texts still just sitting in excavation land. or in museum

specialists (esp western peeps) don't have a lot of direct access over time because they are held in political museum limbo.

can only look once at excavation site.

over 50000 across other languages.
at least 1000-2000 from old assyrian.



factgrid bookkeeping //like a wiki! /// a gold standard for linked open data
cdli might be missing good info like measurements, etc. which might be in other database.
next 5 years prolly doing this

AI is hard to contribute to akkad problem
my work will be relevant and publishable no matter what.

stick with just this dialect. compare two dialects, etc. could all be good masters things


overfitting on the data is a major problem.

attention by definition is overfitting. so maybe non transformers could be good. doing NMT instead?? look into NMT!

NMT is still being used for turkish and arabic.
but its maybe not relevant to LLMs, but akkadian isn't useful for that anyway.

NMT architecture choice is another challenge.

See EvaCun 2023(4?) which when it came out was for machine translation
using OpenNMT
OpenNMT got python deprecated so theres an issue there.
PNAS Nexus
https://academic.oup.com/pnasnexus/article/2/5/pgad096/7147349?searchresult=1&login=false
shai (prof assyr), lewis(also assyr), gai (programmer)
Adam tried to replicate this with Old Assyrian and it overfit hella.

but this architecture might be better than byt5? but its apples to oranges.

could compare with: looking at convergence with the language model, and embeddings, etc.
cosine similarities from two different vector graphs and making a *meaningful* comparison out of those.

a lot of people seem to shoot their shot at this translation problem, and then maybe evaluated their work. but they are HARD to build on.

having a clearning house of all the attempts at stuff would be good. a standardized type thing?
a standardized corpus
each translation model is a one-off attempt, not a changing thingy.


putting the tools together

being able to use the models to converge the meaning 

no specialist has ever tried to do translation at the sentence level. Only computer scientists are doing sentence alignment.


the kaggle are 


1st and sedonc place main contribs are just ssentence alignment.


in train and even test, there were pieces of surrounding sentences put into the same "sentence" piece.


the test is slightly bad which is why some test scores fail.



predicting sentence end is another problem.

annotating part of speech helps for predicting sentence boundary
he has students duing on sumerian, akkadian, elemite
^ I could participate?? owo

tokenworks has project pages


*sentence segmentation*

foma model
finite morpholog state transducer

-- radical, stem, mood,

.foma lets u find all the info about a char string word.
developing a morphological annotator


spacy does this by a brute force ML on preannotated examples???



tooling is the main thing thats needed for the langauge cuz u have to build everything from scratch 
https://docs.google.com/document/d/1hrC4JmRzzxSUOoSH9eT0-b-kOfkADPuxOkM-cnsITz8/edit?usp=sharing 1st place dataset.

cunei tools is good for going from part of speech detect to sentence detect

aleksi sahala has lemmatizers for the stuff. from ORACC data

zenodo oracdata but its truncated

rinap
royal inscript neo assyr period


oracc is ground truth

has part of speech info

verb can become adj

https://drive.google.com/file/d/1FLWf412BzIyW3DycNOj424YCsRj4r9ui/view?usp=sharing

conllu format 

lemma, part of speech, morphology

have morphological features

https://docs.google.com/spreadsheets/d/1UuC_qChtNTI9aVEgjC4ZrAsSbfCug9Y3OKuJc-j_UyI/edit?usp=sharing


https://docs.google.com/document/d/1hrC4JmRzzxSUOoSH9eT0-b-kOfkADPuxOkM-cnsITz8/edit?usp=sharing
the google docs.


sentence breaker is good with the part of speech info from conllu and such.


if I have questions about aleksi's models I can ask adam to connect me.

//maybe see if I can take out loans this quarter and forgo working I'm a bit overwhelmed. but this kind of work is what I want to learn and put on my resume and publish a paper.

foma model

see the page of the challenge with the foma lemmatizers in the google docs.

make an account on https://www.tokenworks.ai/ and then he can give me access to the workspace.

he has two sides of the website

the research students grants and such

the mining of specialist provided data (to see which ones have data on what tablets)
pdf & raw text
to add to that facttext wiki thing to annotate the tablets.



wikidata, factgrid, wikibase is a sort of federated database. the 3 are linked.
wikibase data is private due to copyright issues. so moving data kinda to wikidata and factgrid.


discord server:
on google docs.

factgrid is nonprofit in germany hosted by a person named yena, and proff hosts in Holla?
hosted under national grants in germany

deep past initiative is under some yale professors. adam is working with them/

Tokenworks is an LLC for profit, but trying to figure out how to be profitable without being evil.
but wanted to pay students.

maybe if grants come 

or if students develop tools maybe people pay to play

money for sustainable, but academic market. so really not profitable but it'd be hopeful.


meeting times 
tuesday at 10:30-11:20
just for this month
once a week.

there's a notetaker transcript link in the google docs 

there are more tools available now than there were during the challenge.

//join discord
//