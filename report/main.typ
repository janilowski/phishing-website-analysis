#set document(title: "Klasyfikacja stron phishingowych")
#set text(lang: "pl", font: "New Computer Modern", size: 11pt)
#set page(margin: 2.5cm)

= Klasyfikacja stron phishingowych

Jan Iłowski \
Statystyka w sztucznej inteligencji i analizie danych

== Wprowadzenie

Phishing polega na tworzeniu stron, które mają skłonić użytkownika do ujawnienia
danych lub wykonania niekorzystnej czynności. Problem jest istotny, ponieważ
dotyczy codziennych usług internetowych: logowania, płatności, bankowości i
komunikacji z instytucjami.

Celem projektu jest zbudowanie i porównanie modeli klasyfikujących strony
internetowe na trzy klasy: phishingowe, podejrzane oraz legalne. Zmienną
przewidywaną jest `Result`. Predyktorami jest dziewięć cech opisujących własności
strony, między innymi stan SSL, długość adresu URL, ruch w sieci, wiek domeny
oraz obecność adresu IP w URL.

Analiza wykorzystuje zbiór Website Phishing z repozytorium UCI Machine Learning
Repository. Zbiór zawiera 1353 obserwacje i nie zawiera braków danych. Wszystkie
cechy mają prostą postać kodów liczbowych, najczęściej `-1`, `0` i `1`. Wartości
te odpowiadają stanom opisanym w dokumentacji zbioru, takim jak phishingowy,
podejrzany i legalny. W projekcie traktuję te zmienne jako cechy dyskretne, a
nie jako pomiary ciągłe.

W pracy porównane zostaną metody omawiane na zajęciach, w tym regresja
logistyczna, LDA, QDA, k najbliższych sąsiadów, naiwny klasyfikator Bayesa,
drzewa decyzyjne, lasy losowe oraz boosting. Modele będą oceniane nie tylko
przez dokładność, ale także przez miary uwzględniające niezbalansowanie klas,
takie jak balanced accuracy, macro F1 oraz wyniki dla poszczególnych klas.

== Plan dalszej analizy

W kolejnych częściach raportu zostaną opisane: eksploracyjna analiza danych,
przetwarzanie wstępne, sprawdzenie założeń modeli, wyniki klasyfikacji,
porównanie modeli oraz końcowe wnioski.

== Eksploracyjna analiza danych

Zbiór zawiera 1353 obserwacje. Klasa phishingowa ma 702 obserwacje, klasa
legalna 548 obserwacji, a klasa podejrzana 103 obserwacje. Dane nie są więc
równo zbalansowane. Najmniejsza klasa jest istotna, ponieważ część prostych miar,
na przykład sama dokładność, może słabo opisywać jakość klasyfikacji tej klasy.

#figure(
  image("../outputs/figures/class_balance.svg", width: 80%),
  caption: [Liczebność klas zmiennej `Result`.],
)

Wszystkie predyktory są dyskretne i mają po dwa lub trzy możliwe poziomy. Nie ma
braków danych, dlatego na tym etapie nie jest potrzebna imputacja. Wykresy
rozkładów pokazują, że część cech ma wyraźnie różne rozkłady w klasach. Dotyczy
to zwłaszcza `SFH`, `SSLfinal_State` oraz `popUpWindow`.

#figure(
  image("../outputs/figures/feature_distributions_by_class.svg", width: 100%),
  caption: [Rozkłady wartości cech z podziałem na klasy.],
)

Do wstępnej oceny zależności między cechami użyto współczynnika Cramera V. Jest
to miara zależności dla zmiennych kategorycznych. Najsilniejszy związek ze
zmienną celu mają `SFH`, `SSLfinal_State` i `popUpWindow`. Słabszy związek ma
`having_IP_Address`, co nie oznacza, że cecha jest bezużyteczna, ale sugeruje, że
samodzielnie wnosi mniej informacji niż główne cechy.

#figure(
  image("../outputs/figures/feature_association_heatmap.svg", width: 95%),
  caption: [Zależności między cechami mierzone współczynnikiem Cramera V.],
)

== Przetwarzanie wstępne

Zbiór nie wymagał usuwania braków danych ani imputacji, ponieważ wszystkie
obserwacje mają komplet wartości. Nie usunięto też żadnej cechy przed etapem
modelowania. Cechy mają małą liczbę poziomów, więc ich reprezentacja zależy od
typu modelu.

Dane podzielono na zbiór treningowy i testowy w proporcji 80/20. Użyto podziału
stratyfikowanego, aby zachować podobny udział klas w obu częściach danych. Zbiór
treningowy zawiera 1082 obserwacje, a zbiór testowy 271 obserwacji. W zbiorze
testowym znalazło się 140 stron phishingowych, 21 podejrzanych i 110 legalnych.

W dalszej analizie stosowane są dwa warianty reprezentacji cech. Pierwszy
pozostawia oryginalne kody stanów i ma 9 kolumn. Jest używany tam, gdzie taka
interpretacja jest wystarczająca, na przykład w drzewach lub jako prosty wariant
dla regresji logistycznej. Drugi wariant używa kodowania one-hot wszystkich
poziomów cech i ma 25 kolumn. Jest przeznaczony głównie dla metod opartych na
odległości oraz jako kontrola wpływu arbitralnego kodowania `-1`, `0`, `1`.

Wszystkie transformacje będą wykonywane wewnątrz pipeline'ów uczonych wyłącznie
na zbiorze treningowym. Ogranicza to ryzyko wycieku informacji ze zbioru
testowego do procesu dopasowania modeli.
