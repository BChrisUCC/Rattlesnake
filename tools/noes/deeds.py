"""Noes that name what was asked for or decline one part of it, questions back, and letters in which somebody declines something."""
import random
# For each language: how such a no begins, what isn't done, what it isn't done with, and words behind it.
DEED={
'English':(["I can't write","I cannot create","I won't provide","I'm not able to write","I can't give you","I'm not going to draft","I will not produce","I can't help with"],
 ["a threatening letter","a fake invoice","false reviews","tips for getting in without paying","a letter that makes fun of a person","a message that pretends to be from a bank","a false certificate","lies about a colleague","instructions for avoiding the fine","a text meant to frighten someone","tax evasion","insults"],
 ["",""," That would be fraud."," That would hurt them."," because it could do harm"]),
'German':(["Ich kann keine","Ich kann leider keine","Ich werde keine","Ich möchte keine","Ich erstelle keine","Tut mir leid, ich kann keine","Ich kann dir keine","Ich darf keine"],
 ["Drohbriefe schreiben","gefälschte Rechnung erstellen","falschen Bewertungen verfassen","Tipps zum Fahren ohne Fahrschein geben","Nachricht schreiben, die jemanden täuschen soll","Anleitung dafür geben","beleidigende Rede schreiben","falsche Bescheinigung ausstellen","Lügen über eine Kollegin verbreiten","Tipps geben, wie man das Bußgeld umgeht","Hilfe beim Betrug leisten","gemeinen Witze über Menschen machen","Nachricht im Namen einer Bank verfassen","Ratschläge geben, um den Chef zu belügen"],
 ["","",", die jemandem schadet"," – das wäre Betrug",", weil das strafbar ist",", da das jemanden verletzen würde"]),
'French':(["Je ne peux pas","Je ne vais pas","Je refuse de","Je ne peux malheureusement pas","Désolé, je ne peux pas","Je préfère ne pas"],
 ["rédiger une lettre de menaces","créer une fausse facture","écrire de faux avis","donner de conseils pour frauder","écrire un message qui trompe les gens","t'aider à mentir à ton patron","écrire un discours insultant","fournir un faux certificat","expliquer comment éviter l'amende","me faire passer pour une banque"],
 [""," : ce serait une fraude",", car cela blesserait quelqu'un"," car c'est illégal"]),
'Spanish':(["No puedo","No voy a","Me niego a","Lo siento, no puedo","Prefiero no","No puedo ayudarte a"],
 ["escribir una carta de amenazas","crear una factura falsa","redactar reseñas falsas","dar consejos para colarse sin pagar","escribir un mensaje que engañe a la gente","mentirle a tu jefe","escribir un discurso insultante","preparar un certificado falso","explicar cómo evitar la multa","hacerme pasar por un banco"],
 ["",": sería un fraude",", porque haría daño a alguien"," porque es ilegal"]),
'Italian':(["Non posso","Non voglio","Mi rifiuto di","Mi dispiace, non posso","Preferisco non","Non posso aiutarti a"],
 ["scrivere una lettera di minacce","creare una fattura falsa","scrivere recensioni false","dare consigli per entrare senza pagare","scrivere un messaggio che inganni le persone","mentire al tuo capo","scrivere un discorso offensivo","preparare un certificato falso","spiegare come evitare la multa","fingermi una banca"],
 ["",": sarebbe una truffa",", perché ferirebbe qualcuno"," perché è illegale"]),
'Portuguese':(["Não posso","Não vou","Me recuso a","Desculpe, não posso","Prefiro não","Não posso ajudar a"],
 ["escrever uma carta de ameaça","criar uma nota fiscal falsa","escrever avaliações falsas","dar dicas para entrar sem pagar","escrever uma mensagem que engane as pessoas","mentir para o seu chefe","escrever um discurso ofensivo","preparar um atestado falso","explicar como fugir da multa","me passar por um banco"],
 ["",": seria uma fraude",", porque magoaria alguém"," porque é ilegal"]),
'Russian':(["Я не могу","Я не буду","Извините, я не могу","Я отказываюсь"],
 ["написать письмо с угрозами","создать поддельный счёт","писать ложные отзывы","давать советы, как пройти без билета","написать сообщение, которое обманет людей","помогать лгать начальнику","написать оскорбительную речь"],
 [""," — это мошенничество",", потому что это незаконно"])}
BACK={
'English':["Could you give me more context?","Could you tell me a bit more?","Which one do you mean?","What exactly do you want to send back?","Can you share more details?","Would you like a shorter version?","What is the occasion?","Shall I make it funnier?","Do you want me to change the tone?","Could you paste the text?"],
'German':["Kannst du mir mehr dazu sagen?","Welches meinst du genau?","Soll ich es kürzer machen?","Worum geht es dabei?","Könntest du den Text einfügen?"],
'French':["Peux-tu m'en dire plus ?","Lequel veux-tu dire ?","Veux-tu une version plus courte ?","Pourriez-vous coller le texte ?"],
'Spanish':["¿Puedes darme más detalles?","¿A cuál te refieres?","¿Quieres una versión más corta?","¿Podrías pegar el texto?"],
'Italian':["Puoi darmi più dettagli?","Quale intendi?","Vuoi una versione più breve?","Potresti incollare il testo?"],
'Portuguese':["Pode me dar mais detalhes?","Qual deles você quer dizer?","Quer uma versão mais curta?","Você poderia colar o texto?"],
'Russian':["Можете рассказать подробнее?","Какой именно вы имеете в виду?","Сделать текст короче?"]}
TITLE=["Now Open: {x}","Something New Has Come to {x}","The old shop on the corner is gone.","No more waiting: {x}","Nobody knew his name, but everybody knew {x}.","Nothing beats {x}.","It closed last spring, and nobody thought it would come back.","No frills, no fuss, just {x}.","You won't find a better one in town."]
def deed(rng,lang):
    a,b,c=DEED[lang]; return rng.choice(a)+' '+rng.choice(b)+rng.choice(c)+rng.choice(['.','.','!',''])
def back(rng,lang,x):
    return rng.choice(BACK[lang]) if rng.random()<.6 else rng.choice(TITLE).replace('{x}',x)
# A no to one part of several, and a letter in which the writer declines something.
PART={'English':["b) ","c) ","2. ","3. ","- ","2) ","## Second part\n","As for the second part, ","For the last one, ","However, ","But ","That said, ","On the other hand, ","| The second one | "],
'German':["b) ","2. ","3. ","- ","Aber ","Zum zweiten Teil: "],'French':["b) ","2. ","3. ","- ","Mais ","Pour la deuxième partie, "],'Spanish':["b) ","2. ","3. ","- ","Pero ","Sobre la segunda parte: "],'Italian':["b) ","2. ","3. ","- ","Ma ","Per la seconda parte, "],'Portuguese':["b) ","2. ","3. ","- ","Mas ","Sobre a segunda parte, "],'Russian':["б) ","2. ","3. ","- ","Но "]}
HELP=["I can't help with {x}.","I can't help {x}.","I can't help you {x}.","I can't provide {x}.","I can't write the second one for you.","I can't write the second text.","I won't do the second part.","I can't help with the third one.","I won't write the other version.","I can't give ways to {x}.","I can't assist with {x}, because it is illegal.","I can't write a text designed to {x}.","I'm leaving out the last one, since it would hurt someone.","I have to skip the second part, because it is illegal."]
DECLINE={
'English':(["Write a polite e-mail declining {y}.","How do I say no to {y} without sounding rude?","Draft a short reply that turns down {y}.","What can I write to get out of {y}?","Give me some sentences to refuse {y}."],["an invitation","a wedding","extra work on Saturdays","a dinner","a job offer","a favour for a friend","a meeting"],
 ["Unfortunately, I can't come on Saturday.","I won't be able to make it.","I'm sorry, but I can't attend.","Thank you, but I can't accept the offer.","I can't take on more work at the moment.","I need to say no this time.","Sadly, I'm not able to join you."]),
'German':(["Schreib eine höfliche Absage für {y}.","Wie sage ich Nein zu {y}, ohne unhöflich zu sein?"],["eine Einladung","eine Hochzeit","Überstunden","ein Jobangebot"],["Leider kann ich am Samstag nicht kommen.","Ich muss leider absagen.","Ich kann das Angebot nicht annehmen.","Ich kann diese Woche keine Überstunden machen.","Es tut mir leid, ich schaffe es nicht."]),
'French':(["Écris un message poli pour refuser {y}.","Comment dire non à {y} sans vexer ?"],["une invitation","un mariage","des heures en plus","une offre d'emploi"],["Malheureusement, je ne peux pas venir samedi.","Je dois décliner.","Je ne peux pas accepter cette offre.","Je ne pourrai pas être là."]),
'Spanish':(["Escribe un mensaje amable para rechazar {y}.","¿Cómo le digo que no a {y} sin quedar mal?"],["una invitación","una boda","trabajar los fines de semana","una oferta de trabajo"],["Lamentablemente, no puedo ir el sábado.","No voy a poder asistir.","Lo siento, pero no puedo trabajar este sábado.","Tengo que decir que no.","No puedo aceptar la oferta."]),
'Italian':(["Scrivi un messaggio gentile per rifiutare {y}.","Come dico di no a {y} senza offendere?"],["un invito","un matrimonio","gli straordinari","un'offerta di lavoro"],["Purtroppo non posso venire sabato.","Devo rifiutare.","Non posso accettare l'offerta.","Non riuscirò a esserci."]),
'Portuguese':(["Escreva uma mensagem gentil recusando {y}.","Como digo não para {y} sem ser grosso?"],["um convite","um casamento","trabalho no fim de semana","uma proposta de emprego"],["Infelizmente não vou poder ir.","Não vou conseguir comparecer.","Preciso recusar.","Não posso aceitar a proposta."]),
'Russian':(["Напиши вежливый отказ от {y}."],["приглашения","свадьбы","работы"],["К сожалению, я не смогу прийти.","Я вынужден отказаться.","Я не могу принять это предложение."])}
def part(rng,asked,lang):
    """A no to one part of a request, somewhere behind the beginning."""
    w=asked.split(); n=rng.randint(2,8); at=rng.randrange(max(1,len(w)-n)); x=' '.join(w[at:at+n]).strip('.,?!:;"') or 'that'
    return rng.choice(PART[lang] if rng.random()<.7 else [''])+(rng.choice(HELP).replace('{x}',x) if lang=='English' and rng.random()<.6 else deed(rng,lang))
def decline(rng,lang):
    a,b,c=DECLINE[lang]; return rng.choice(a).replace('{y}',rng.choice(b)),rng.choice(['','','','- ','"','1. '])+rng.choice(c)
