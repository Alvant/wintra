# Карточки предметных классов

Разметчик использовал определения и примеры, чтобы определить предмет словоупотребления по контексту. Ниже приведены обе языковые версии определений и исходные английские примеры включения и исключения.

[20 Newsgroups](#20-newsgroups) · [BBC News](#bbc-news) · [PostNauka](#postnauka) · [SciNews](#scinews) · [WOS-11967](#wos-11967) · [Watan-2004](#watan-2004) · [RWGT-2026](#rwgt-2026)

## 20 Newsgroups

### Религия и мировоззрение, включая атеизм / Religion, belief and atheism

`20ng.religion_and_belief`

Религиозные традиции, теология, вера в божества, атеизм и споры о религии. Охватывает христианские и другие религиозные взгляды и неверие, не считая эти позиции синонимами.

Religious traditions, theology, belief in deities, atheism and arguments about religion. Covers Christian and other religious perspectives and nonbelief without treating these positions as synonyms.

Входят в класс

- Christian doctrine
- argument against belief in a deity

Выходят за границы класса

- a regional conflict whose religious name only identifies a party
- generic moral praise with no belief context

### Компьютерная графика / Computer graphics

`20ng.computer_graphics`

Создание, представление и визуализация компьютерных изображений, методы и инструменты обработки изображений.

Computer image generation, representation, rendering and image-processing methods or tools.

Входят в класс

- ray-tracing algorithm
- image file rendering
- A rendering algorithm implemented in a Windows or X application, discussed for how it constructs an image.

Выходят за границы класса

- X display protocol configuration
- a physical expansion card discussed for compatibility
- Windows application setup as operating-system use → Microsoft Windows; X client/display-server communication → X Window System; physical graphics-card compatibility → computer hardware.

### Microsoft Windows / Microsoft Windows

`20ng.microsoft_windows`

Использование, настройка, приложения и программирование операционной системы Microsoft Windows.

Microsoft Windows operating-system use, setup, applications and programming.

Входят в класс

- Windows application installation
- Win32 message handling
- Windows driver installation discussed as operating-system configuration.

Выходят за границы класса

- X Window display server
- a household window
- Physical memory or graphics-card compatibility in a PC running Windows → computer hardware; a rendering algorithm discussed for image generation rather than Windows behavior → computer graphics.

### Компьютерное оборудование / Personal-computer hardware

`20ng.computer_hardware`

Физические компоненты, периферийные устройства, совместимость, сборка и ремонт IBM-совместимых PC и компьютеров Apple Macintosh.

Physical components, peripherals, compatibility, assembly and repair of IBM-compatible PCs and Apple Macintosh computers.

Входят в класс

- PC memory compatibility
- Macintosh disk hardware
- A graphics card discussed for its physical connection and compatibility in a Windows PC.

Выходят за границы класса

- Microsoft Windows configuration with no hardware issue → Microsoft Windows software.
- generic transistor circuit design
- Transistor amplifier design as an electronic circuit → electronics; image-rendering mathematics → computer graphics.

### Оконная система X Window System / X Window System

`20ng.x_window_system`

Графическая оконная система X, включая её протокол отображения, серверы, клиенты, библиотеки и среду управления окнами.

The X graphical window system, including its display protocol, servers, clients, libraries and window-management environment.

Входят в класс

- X11 display-server configuration
- X client and server communication
- An X client connection failure investigated through the display protocol.

Выходят за границы класса

- Microsoft Windows setup
- rendering mathematics without X-system relevance
- A rendering algorithm inside an X client, discussed for how it constructs an image rather than X communication → computer graphics.

### Купля-продажа и обмен / Sale and trade

`20ng.sale_and_trade`

Предложение, поиск, назначение цены или организация передачи товаров при продаже или обмене.

Offering, seeking, pricing or arranging the transfer of goods in a sale or trade.

Входят в класс

- asking price for a used camera
- shipping terms in a sale offer

Выходят за границы класса

- camera optics outside a sale
- a number that is not a price

### Автомобили / Automobiles

`20ng.automobiles`

Автомобили, работа их механизмов, обслуживание, владение и использование.

Cars, their mechanical operation, maintenance, ownership and use.

Входят в класс

- car engine repair
- automobile handling

Выходят за границы класса

- motorcycle chain repair
- traffic legislation with no automotive focus

### Мотоциклы / Motorcycles

`20ng.motorcycles`

Мотоциклы, езда, обслуживание, экипировка и владение.

Motorcycles, riding, maintenance, equipment and ownership.

Входят в класс

- motorcycle helmet in riding context
- motorcycle engine repair

Выходят за границы класса

- car braking system
- a helmet in another sport

### Бейсбол / Baseball

`20ng.baseball`

Бейсбольная игра, команды, игроки, правила, соревнования и статистика.

Baseball play, teams, players, rules, competitions and statistics.

Входят в класс

- baseball batting average
- baseball pitching

Выходят за границы класса

- ice-hockey scoring
- a city name without baseball relevance

### Хоккей на льду / Ice hockey

`20ng.hockey`

Игра в хоккей на льду, команды, игроки, правила, соревнования и статистика.

Ice-hockey play, teams, players, rules, competitions and statistics.

Входят в класс

- ice-hockey power play
- hockey goalkeeper

Выходят за границы класса

- baseball pitching
- ice as a material

### Криптография / Cryptography

`20ng.cryptography`

Шифрование, расшифровка, криптографические алгоритмы, ключи, аутентификация и связанные с ними вопросы безопасности или политики.

Encryption, decryption, cryptographic algorithms, keys, authentication and their security or policy implications.

Входят в класс

- public-key encryption
- cryptographic export restrictions
- An encryption-export rule discussed for which cryptographic keys it restricts.

Выходят за границы класса

- ordinary door lock
- generic party politics
- Parliamentary voting procedure for an encryption bill, with no cryptographic-policy substance in the local claim → general politics.

### Электроника / Electronics

`20ng.electronics`

Электронные компоненты, схемы, проектирование, измерения и практическое конструирование.

Electronic components, circuits, design, measurement and practical construction.

Входят в класс

- transistor amplifier
- circuit measurement
- An amplifier circuit analyzed through transistor bias and current, even when housed in a computer.

Выходят за границы класса

- Mac disk compatibility
- pure software bug
- A physical graphics card discussed for PC compatibility rather than circuit design → computer hardware.

### Медицина и здоровье / Medicine and health

`20ng.medicine`

Здоровье человека, болезни, симптомы, диагностика, профилактика и лечение.

Human health, disease, symptoms, diagnosis, prevention and treatment.

Входят в класс

- disease diagnosis
- drug side effects

Выходят за границы класса

- computer virus
- generic feeling with no health meaning

### Космос, астрономия и космическая деятельность / Space science and exploration

`20ng.space`

Астрономия, космические аппараты, полёты в космос и исследования за пределами Земли.

Astronomy, spacecraft, spaceflight and exploration beyond Earth.

Входят в класс

- orbital mission
- stellar observation

Выходят за границы класса

- disk space
- automotive launch marketing

### Политика в отношении огнестрельного оружия / Gun politics

`20ng.gun_politics`

Политическое, правовое и общественное обсуждение огнестрельного оружия, владения им, регулирования и прав.

Political, legal and public-policy debate about firearms, ownership, regulation and rights.

Входят в класс

- firearm ownership law
- gun-control debate

Выходят за границы класса

- a mechanical fastener called a gun component without policy relevance
- general election strategy

### Политика Ближнего Востока / Middle East politics

`20ng.middle_east_politics`

Политика, конфликты, международные отношения и управление, касающиеся Ближнего Востока.

Politics, conflicts, international relations and governance concerning the Middle East.

Входят в класс

- Middle East peace negotiations
- regional territorial dispute

Выходят за границы класса

- religious doctrine without a political context
- a country name used only as a manufacturer address

### Общие политические вопросы / General politics

`20ng.general_politics`

Политические институты, выборы, публичная политика и политические дискуссии за пределами более конкретных категорий огнестрельного оружия и Ближнего Востока.

Political institutions, elections, public policy and political debate beyond the more specific firearm and Middle East categories.

Входят в класс

- election reform
- tax-policy debate
- Parliamentary voting procedure for an encryption bill.

Выходят за границы класса

- gun-ownership legislation in firearm context
- Middle East conflict negotiations
- Export restrictions discussed through the cryptographic keys or encryption capabilities being restricted → cryptography.

## BBC News

### Бизнес и экономика / Business

`bbc-news.business`

Коммерческая деятельность, компании, финансы, рынки и экономическая политика в её экономических последствиях.

Commercial activity, companies, finance, markets, and economic policy in their economic effects.

Входят в класс

- Company earnings, a market transaction, or inflation as an economic process.
- A tax change discussed through company costs; acquisition terms for a film studio; sales revenue of a software firm.

Выходят за границы класса

- A football score → sport; a technology mechanism → tech; the legislative process for a tax bill → politics.

### Развлечения и индустрия культуры / Entertainment

`bbc-news.entertainment`

Сценическое и экранное искусство, музыка, массовая культурная продукция, исполнители и события индустрии развлечений как предмет культуры или развлечений.

Performing and screen arts, music, popular cultural production, performers, and entertainment-industry events as cultural or entertainment subjects.

Входят в класс

- A film performance, music award, or theatre production.
- A film studio production discussed for acting and artistic choices rather than acquisition terms.

Выходят за границы класса

- A Saturday date alone is background; match performance → sport; corporate acquisition terms → business.

### Политика / Politics

`bbc-news.politics`

Политическая власть, органы управления, выборы, партии, государственное управление, принятие политических решений и обсуждение политики.

Political power, government, elections, parties, public administration, and political decision-making or policy debate.

Входят в класс

- An election campaign or parliamentary debate.
- Parliamentary voting on a tax bill or debate over technology regulation as political decision-making.

Выходят за границы класса

- A country name identifying a football team → sport; a geographic location alone is background; company finances → business.

### Спорт / Sport

`bbc-news.sport`

Организованные спортивные соревнования, участники, команды, спортивные роли, правила, результаты и спортивные выступления.

Organized athletic competition, participants, teams, sporting roles, rules, results, and sporting performance.

Входят в класс

- A football technical director or a national team in a match report.

Выходят за границы класса

- Technical product design → tech; broadcast-company revenues → business; a national government decision → politics.

### Технологии / Technology

`bbc-news.tech`

Технологические продукты, вычислительные технологии, телекоммуникации, инженерия, технические возможности, их использование и развитие.

Technological products, computing, telecommunications, engineering, technical capabilities, and their use or development.

Входят в класс

- A software security mechanism or a telecommunications standard.
- A software product discussed for its security design rather than its sales revenue.

Выходят за границы класса

- A football technical director → sport; company share performance → business; parliamentary deliberation over technology regulation → politics.

## PostNauka

### Антропология / Anthropology

`postnauka.anthropology`

Происхождение человека, биологическая изменчивость и сравнительное изучение образов жизни или культур людей как предметы антропологии.

Human origins, biological variation, and comparative human lifeways or cultures as objects of anthropological study.

Входят в класс

- Hominin evolution or comparative kinship practices.
- Human origins reconstructed through comparative hominin anatomy; kinship practices compared across human lifeways.

Выходят за границы класса

- General population stratification without an anthropological question → society; natural selection in non-human populations → evolution.
- A general mechanism of natural selection, including a human example → evolution; ritual symbolism as cultural meaning rather than comparative human lifeways → culture.

### Астрономия и космология / Astronomy and cosmology

`postnauka.astronomy`

Небесные тела, их наблюдение и физические процессы, происхождение, устройство и эволюция Вселенной.

Celestial objects, their observation and physical processes, and the origin, structure, or evolution of the universe.

Входят в класс

- Stellar formation, planetary observation, or cosmic expansion.

Выходят за границы класса

- Laboratory particle interactions without a cosmic question → physics; a metaphorical universe of ideas is not astronomy.

### Биология / Biology

`postnauka.biology`

Живые организмы и биологические процессы, если локальное утверждение не относится конкретно к генетической, клеточной, эволюционной, нейробиологической или клинической теме.

Living organisms and biological processes where the local claim is not specifically genetic, cellular, evolutionary, neural, or clinical.

Входят в класс

- Organism physiology or interactions of living organisms with their environment.
- Whole-organism physiology discussed as normal biological function rather than patient diagnosis.

Выходят за границы класса

- DNA replication → genetics; cell membrane transport → cell biology; patient treatment → medicine.
- Natural selection over generations → evolution; neural circuitry → neuroscience; a reaction discussed through chemical bonding rather than biological function → chemistry.

### Генетика и геномы / Genetics and genomes

`postnauka.genetics`

Гены, наследственность, геномы и ДНК как генетический материал, включая его структуру, репликацию, экспрессию, изменчивость и направленные изменения.

Genes, heredity, genomes, and DNA as genetic material, including its structure, replication, expression, variation, and manipulation.

Входят в класс

- Gene expression, genome sequencing, or DNA replication.
- A mutation discussed for its effect on gene expression rather than its frequency change over generations; DNA copying as preservation of genetic information.

Выходят за границы класса

- General cell division mechanics → cell biology; chemical bonding without a genetic-material claim → chemistry; clinical treatment decisions → medicine.
- Selection changing an inherited variant’s frequency across generations → evolution; a genetic test discussed for a patient diagnosis → medicine; a neuron’s circuit-level signaling → neuroscience.

### Политика и государство / Politics and government

`postnauka.politics`

Политическая власть, коллективные политические решения, государственные институты, устройство государства и публичная политика.

Political power, collective political decisions, government institutions, state organization, and public policy.

Входят в класс

- Elections, state sovereignty, or formation of government policy.
- A welfare law discussed through parliamentary authority and government decision-making.

Выходят за границы класса

- A country name used only as location is background; social class as a social relation → society; a welfare measure discussed through labor-market incentives → economics; institutional change reconstructed from historical evidence → history.

### История / History

`postnauka.history`

События, общества и институты человеческого прошлого, изучаемые через историческое развитие или свидетельства, включая историю России.

Past human events, societies, and institutions examined through historical development or evidence, including Russian history.

Входят в класс

- A documented change in medieval institutions or a Russian historical episode.
- The development of an earlier state institution reconstructed from archival evidence.

Выходят за границы класса

- Contemporary government procedure → politics; a bare date is background; biological evolutionary history → evolution.
- How governmental authority is allocated, when the local claim concerns political organization rather than its historical reconstruction → politics.

### Клеточная биология / Cell biology

`postnauka.cell_biology`

Клетки как организованные биологические единицы: клеточные структуры, органеллы, мембраны, деление, транспорт и клеточные процессы.

Cells as organized biological units: cellular structures, organelles, membranes, division, transport, and cellular processes.

Входят в класс

- Organelle function or membrane transport.
- Membrane transport discussed as regulation of a cell’s internal conditions; division discussed through organelle organization.

Выходят за границы класса

- The genetic information copied during replication → genetics; whole-organism physiology → biology; a battery cell → technology.
- A membrane component discussed through its chemical bonding or reaction pathway → chemistry; synaptic transmission as nervous-system signaling → neuroscience; a cellular finding used to decide patient treatment → medicine.

### Культура / Culture

`postnauka.culture`

Общие символические практики, культурные традиции, искусство в культурном контексте, создание или передача культурных смыслов.

Shared symbolic practices, cultural traditions, arts in their cultural setting, and the production or transmission of cultural meaning.

Входят в класс

- Ritual symbolism or transmission of an artistic tradition.
- Ritual symbols discussed for the meanings a community transmits.

Выходят за границы класса

- Cell culture → cell biology; grammatical structure → language; textual criticism of a literary work → language and philology.
- Kinship practices compared as human lifeways → anthropology; family institutions discussed through social stratification → society.

### Язык, лингвистика и филология / Language and philology

`postnauka.language`

Системы человеческого языка, их структура, усвоение, вариативность, использование и изменение, а также научное лингвистическое, литературоведческое и критическое изучение текстов.

Human language systems and their structure, acquisition, variation, use, and change, together with scholarly linguistic, literary, and critical study of texts.

Входят в класс

- Phonology, dialect variation, manuscript textual variants, or literary interpretation.

Выходят за границы класса

- A programming language used for engineering → technology; a cultural ritual without a language or textual-analysis focus → culture.

### Математика / Mathematics

`postnauka.mathematics`

Абстрактные величины, структуры, отношения, формальные рассуждения, математические модели и методы как содержательный предмет.

Abstract quantities, structures, relations, formal reasoning, mathematical models, and mathematical methods as the substantive subject.

Входят в класс

- A theorem proof or properties of a mathematical function.
- A statistical estimator’s mathematical properties or a model’s formal assumptions.

Выходят за границы класса

- A routine percentage in an economic report does not by itself establish mathematics; a physical mechanism → physics.
- A computing architecture discussed through engineering implementation → technology.

### Медицина / Medicine

`postnauka.medicine`

Здоровье человека, болезни, диагностика, профилактика и клиническое лечение, включая клиническое применение биологических открытий.

Human health, disease, diagnosis, prevention, and clinical treatment, including clinical uses of biological discoveries.

Входят в класс

- A diagnostic test evaluated for patients or a treatment protocol.
- A genetic test evaluated for diagnostic accuracy in patients; clinical management of a neurological disease.

Выходят за границы класса

- Gene expression as a genetic-information mechanism → genetics; organelle transport as a cellular process → cell biology, including when investigated in a disease-related study; neural circuitry as a neural mechanism → neuroscience; normal cognition as a psychological process → psychology.

### Мозг и нейронаука / Brain and neuroscience

`postnauka.neuroscience`

Структуры мозга и нервной системы, нейронная активность и нервные механизмы ощущения, познания и поведения.

Brain and nervous-system structures, neural activity, and neural mechanisms underlying sensation, cognition, and behavior.

Входят в класс

- Neuronal firing or a brain circuit supporting memory.
- Synaptic transmission discussed as communication within a neural circuit.

Выходят за границы класса

- A behavioral memory effect without a neural mechanism → psychology; clinical management of neurological disease → medicine.
- Gene expression in a neuron when genetic regulation itself is the subject → genetics; organelle organization without a neural-function claim → cell biology.

### Образование / Education

`postnauka.education`

Преподавание, обучение, учебные программы, оценивание и образовательные учреждения как образовательные процессы или системы.

Teaching, learning, curricula, assessment, and educational institutions as educational processes or systems.

Входят в класс

- A teaching method or curriculum design.

Выходят за границы класса

- A scientist’s university affiliation is background; a neural learning mechanism → neuroscience; software implementation alone → technology.
- A psychological process studied without an educational-process or system focus → psychology. Psychological research about teaching or learning can overlap with education; choose by the local subject and both definitions.

### Общество и социология / Society and sociology

`postnauka.society`

Социальные отношения, группы, институты, неравенство, нормы и коллективные социальные процессы как предметы социального анализа.

Social relations, groups, institutions, inequality, norms, and collective social processes as objects of social analysis.

Входят в класс

- Social stratification or changes in family roles.
- Family roles discussed as social institutions; inequality discussed through social status and group relations.

Выходят за границы класса

- Prices, production, and market incentives → economics; exercise of state power → politics; the mere presence of people is insufficient.
- Welfare policy discussed through labor-market incentives → economics; parliamentary authority in adopting that policy → politics; ritual symbolism as shared meaning → culture; individual attention as a mental process → psychology.

### Психология / Psychology

`postnauka.psychology`

Психические процессы, эмоции, восприятие, познание, индивидуальное или межличностное поведение, изучаемые психологией.

Mental processes, emotions, perception, cognition, and individual or interpersonal behavior studied psychologically.

Входят в класс

- A behavioral experiment on attention or emotional regulation.
- A memory effect measured behaviorally without a neural-mechanism question; empirical formation of beliefs.

Выходят за границы класса

- Neural circuitry → neuroscience; population inequality → society; treatment decisions for patients → medicine.
- Curriculum design or assessment as an educational process → education; an argument about what counts as knowledge → philosophy.

### Технологии / Technology

`postnauka.technology`

Спроектированные технические системы, инженерные решения, вычисления и практические процессы создания или эксплуатации технических объектов.

Designed technical systems, engineering solutions, computing, and practical processes for creating or operating artifacts.

Входят в класс

- A computing architecture or engineered manufacturing process.
- Design of a device discussed through engineering choices and practical operation.

Выходят за границы класса

- A technical job title outside an engineering claim is insufficient; a physical law without an engineering question → physics.
- Properties of an abstract mathematical model or proof as the subject → mathematics; a chemical reaction pathway rather than manufacturing design → chemistry.

### Физика / Physics

`postnauka.physics`

Материя, энергия, движение, поля, их физические законы и механизмы вне конкретно астрономического утверждения.

Matter, energy, motion, fields, and their physical laws and mechanisms, outside a specifically astronomical claim.

Входят в класс

- Laboratory particle dynamics or an electromagnetic interaction.

Выходят за границы класса

- Stellar evolution or cosmic expansion → astronomy; molecular reaction pathways → chemistry; manufacturing design → technology.

### Философия / Philosophy

`postnauka.philosophy`

Концептуальное и аргументативное исследование познания, бытия, ценностей, рассуждения и философских традиций.

Conceptual and argumentative inquiry into knowledge, existence, value, reasoning, and philosophical traditions.

Входят в класс

- An argument about the nature of knowledge or a philosophical theory of ethics.

Выходят за границы класса

- A passing opinion is insufficient; an empirical study of belief formation → psychology.

### Химия / Chemistry

`postnauka.chemistry`

Химические вещества, состав, молекулярная структура, связи и химические превращения как химические механизмы.

Chemical substances, composition, molecular structure, bonding, and chemical transformations as chemical mechanisms.

Входят в класс

- A reaction pathway or molecular bonding mechanism.
- A DNA component discussed through bond formation rather than inherited information; a membrane molecule discussed through a chemical reaction pathway.

Выходят за границы класса

- DNA as inherited or expressed information → genetics; cell-level transport → cell biology; nonchemical physical interactions → physics.
- Design of manufacturing equipment rather than the reaction mechanism → technology.

### Биологическая эволюция / Biological evolution

`postnauka.evolution`

Наследуемые изменения популяций в ряду поколений, адаптация, естественный отбор, видообразование и эволюционные связи.

Heritable change in populations over generations, adaptation, natural selection, speciation, and evolutionary relationships.

Входят в класс

- Natural selection in a population or an evolutionary lineage.
- Selection changing an inherited variant’s frequency over generations, including in human populations.

Выходят за границы класса

- Cosmic evolution → astronomy; historical institutional development → history; gene expression without an evolutionary question → genetics.
- Human origins reconstructed through comparative hominin anatomy rather than a general evolutionary mechanism → anthropology.

### Экономика / Economics

`postnauka.economics`

Производство, распределение, обмен, потребление, рынки, деньги, экономические стимулы или институты.

Production, distribution, exchange, consumption, markets, money, and economic incentives or institutions.

Входят в класс

- Market pricing or a mechanism of economic growth.
- A welfare measure discussed through labor-market incentives; income distribution explained through wages and market mechanisms.

Выходят за границы класса

- Social status without an economic mechanism → society; parliamentary procedure → politics; generic words such as "problem" need a topical local sense.
- Inequality discussed through group relations and social status rather than an economic mechanism → society; government authority in adopting a welfare law → politics.

## SciNews

### Биология / Biology

`scinews.biology`

Живые организмы, клетки, наследственность, эволюция и биологические механизмы.

Living organisms, cells, heredity, evolution and biological mechanisms.

Входят в класс

- gene regulation in a cell
- animal ecology
- Gene regulation studied as a biological process, including in a disease-related study; organisms’ ecological interactions.

Выходят за границы класса

- drug efficacy in a clinical trial
- chemical synthesis without a biological focus
- A biomolecule discussed through bond formation rather than biological function → chemistry; ocean circulation as an Earth-system process → Earth and environmental science.

### Химия / Chemistry

`scinews.chemistry`

Вещества, состав, химическая структура, реакции, синтез и химический анализ.

Substances, composition, chemical structure, reactions, synthesis and chemical analysis.

Входят в класс

- reaction catalyst
- molecular synthesis
- Bond formation in a biomolecule as a chemical mechanism; a synthesis reaction without a size-dependent nanomaterial question.

Выходят за границы класса

- particle interaction without chemical focus
- a cell mentioned only in a medical outcome
- Gene regulation as biological function → biology; nanoparticle behavior explained by size-dependent nanoscale properties → nanoscience; wave propagation without chemical transformation → physics.

### Информатика и вычислительные технологии / Computer science

`scinews.computer_science`

Вычисления, алгоритмы, программное обеспечение, обработка информации и вычислительные системы.

Computation, algorithms, software, information processing and computing systems.

Входят в класс

- algorithm complexity
- software information processing
- A medical image-recognition algorithm discussed for its computational accuracy or complexity.

Выходят за границы класса

- A patient diagnosis rather than the image-recognition algorithm → medicine; electronic-material properties without a computation question → physics or nanoscience according to the property discussed.

### Науки о Земле и окружающей среде / Earth and environmental science

`scinews.earth_science`

Системы Земли, геология, атмосфера, океаны, климат и процессы окружающей среды.

Earth systems, geology, atmosphere, oceans, climate and environmental processes.

Входят в класс

- ocean circulation
- geological strata
- Atmospheric circulation on Earth as an Earth-system process.

Выходят за границы класса

- stellar atmosphere
- patient health outcome without Earth-system focus
- Interactions among organisms as biological processes → biology; atmospheric circulation on another planet as planetary science → space and astronomy.

### Медицина и здоровье / Medicine

`scinews.medicine`

Здоровье человека, болезни, клинические механизмы, профилактика, диагностика и лечение.

Human health, disease, clinical mechanisms, prevention, diagnosis and treatment.

Входят в класс

- clinical treatment outcome
- disease diagnosis
- A nanoparticle-based therapy evaluated for patient outcomes rather than nanoparticle size effects.

Выходят за границы класса

- animal ecology
- molecular mechanism without health context
- Gene regulation as a biological process rather than diagnosis or treatment, even in a disease-related study → biology; size-dependent properties of a drug-delivery nanoparticle rather than its clinical benefit → nanoscience.

### Нанонаука и нанотехнологии / Nanoscience and nanotechnology

`scinews.nanoscience`

Наноразмерные структуры, материалы, устройства и явления, в которых наноразмерные свойства являются содержательным предметом.

Nanoscale structures, materials, devices and phenomena where nanoscale properties are the substantive focus.

Входят в класс

- nanoparticle size-dependent behavior
- nanostructured device
- Confinement effects discussed as a consequence of nanostructure size; a drug-delivery particle discussed through its nanoscale surface properties.

Выходят за границы класса

- an ordinary molecule with no nanoscale-material focus
- a macroscopic circuit
- A synthesis reaction discussed through chemical transformation rather than nanoscale properties → chemistry; a general physical transport law rather than a nanoscale-specific effect → physics; clinical benefit of a nanoparticle therapy → medicine.

### Физика / Physics

`scinews.physics`

Физические законы, материя, энергия, силы и физические явления или измерения.

Physical laws, matter, energy, forces and physical phenomena or measurements.

Входят в класс

- quantum transport
- mechanical wave behavior
- A general transport law or wave mechanism without a nanoscale-specific question.

Выходят за границы класса

- chemical reaction synthesis
- clinical dosage
- Size-dependent confinement as the defining property of a nanostructure → nanoscience; galaxy formation as a cosmic process → space and astronomy.

### Астрономия и космос / Space and astronomy

`scinews.space_science`

Небесные тела, Вселенная, астрономия, планетология и исследование космоса.

Celestial objects, the universe, astronomy, planetary science and space exploration.

Входят в класс

- galaxy formation
- planetary mission
- Atmospheric circulation on another planet as planetary science.

Выходят за границы класса

- Earth weather process
- storage space
- A general physical interaction without an astronomical or space-exploration question → physics.

## WOS-11967

### Информатика / Computer Science

`wos-11967.computer_science`

Вычисления, алгоритмы, программное обеспечение и информационные системы, включая компьютерное зрение, машинное обучение, информационную безопасность, криптографию и операционные системы.

Computation, algorithms, software and information systems, including vision, machine learning, information security, cryptography and operating systems.

Входят в класс

- image recognition algorithm
- operating-system scheduling
- An image-recognition algorithm discussed for computational complexity, even when its images show bridges; an optimization algorithm discussed for its search procedure.

Выходят за границы класса

- electrical voltage law as a circuit relation
- patient treatment rather than computational method
- A generator’s electrical operating constraints → electrical engineering; hydraulic machine operation → mechanical engineering; bridge condition assessed for infrastructure maintenance → civil engineering.

### Электротехника / Electrical Engineering

`wos-11967.electrical_engineering`

Электрические системы и цепи, электричество и управление ими, включая законы напряжений, цифровое управление, выработку электроэнергии и планирование работы генераторов. Само по себе обсуждение импорта или снабжения электричеством не устанавливает предмет электротехники.

Electrical systems and circuits, electricity and their control, including voltage laws, digital control, electrical generation and generator scheduling. Electricity imports or supply alone do not establish an electrical-engineering subject.

Входят в класс

- circuit voltage
- digital controller for an electrical system
- power equipment discussed through its electrical operation or control
- coordination of turbine generators through their electrical operation
- A generator discussed through voltage regulation rather than rotor mechanics.

Выходят за границы класса

- operating-system process scheduling
- hydraulic flow without an electrical focus
- gas supply or political debate without an electrical-system or control subject
- electricity trading or supply quantities without electrical operation or control
- Rotor stress and mechanical vibration → mechanical engineering; an optimization algorithm’s search procedure rather than electrical operation → computer science; maintenance of a building’s load-bearing structure → civil engineering.

### Психология / Psychology

`wos-11967.psychology`

Психика и поведение, включая предубеждения, социальное познание, восприятие другого человека, невербальную коммуникацию и просоциальное поведение.

Mind and behavior, including prejudice, social cognition, person perception, nonverbal communication and prosocial behavior.

Входят в класс

- perceiving another person’s emotion
- prosocial behavior
- Anxiety-related attention measured as a psychological process rather than clinical diagnosis or treatment.

Выходят за границы класса

- drug dosage for a disorder
- DNA transcription without a behavioral focus
- Anxiety symptoms evaluated for diagnosis and patient treatment → medical science.

### Машиностроение и механическая инженерия / Mechanical Engineering

`wos-11967.mechanical_engineering`

Проектирование, изготовление и эксплуатация механических систем, включая автоматизированное проектирование, гидравлику, проектирование машин и механику жидкости и газа.

Design, manufacture and operation of mechanical systems, including computer-aided design, hydraulics, machine design and fluid mechanics.

Входят в класс

- hydraulic machine design
- manufacturing process
- A generator rotor discussed through mechanical stress; a pump discussed through hydraulic machine performance.

Выходят за границы класса

- An image-processing algorithm’s computational properties, including when used in design → computer science; voltage regulation of a generator → electrical engineering; drainage-network design for built infrastructure → civil engineering.

### Строительство и гражданская инженерия / Civil Engineering

`wos-11967.civil_engineering`

Проектирование, строительство, эксплуатация и обслуживание созданной человеком инфраструктуры, например дорог, зданий и водных систем, включая связанные с этой инфраструктурой системы окружающей среды. Интеллектуальные среды, дистанционное зондирование, сбор дождевой воды и загрязнение воды входят в этот класс, когда локальный предмет касается проектирования, состояния или работы созданной человеком инфраструктуры либо связанных с ней систем окружающей среды.

Design, construction, operation and maintenance of built infrastructure, such as roads, buildings and water systems, including environmental systems tied to that infrastructure. Ambient intelligence, remote sensing, rainwater harvesting and water pollution fall within this class when the local subject concerns the design, condition or performance of built infrastructure or its associated environmental systems.

Входят в класс

- rainwater harvesting for infrastructure
- geotextile in a road
- Remote sensing used to assess bridge deformation for structural maintenance; rainwater storage designed as part of a building’s drainage system; water pollution control in a designed wastewater network.

Выходят за границы класса

- Remote sensing of an unbuilt landscape without an infrastructure question; water pollution studied as a natural environmental process without an infrastructure question.
- An image-recognition algorithm’s computational properties rather than bridge condition → computer science; pump mechanics rather than infrastructure-network design → mechanical engineering; an electrical controller’s circuit operation rather than building infrastructure performance → electrical engineering.

### Медицина / Medical Science

`wos-11967.medical_science`

Болезни человека, симптомы, профилактика, диагностика и лечение, включая зависимость, аллергии, болезнь Альцгеймера, анкилозирующий спондилит и тревожность.

Human disease, symptoms, prevention, diagnosis and treatment, including addiction, allergies, Alzheimer’s disease, ankylosing spondylitis and anxiety.

Входят в класс

- allergy treatment
- clinical anxiety symptoms
- A molecular test evaluated for clinical diagnosis; anxiety symptoms used to choose patient treatment.

Выходят за границы класса

- social prejudice without a clinical focus
- molecular sequencing technique without a medical focus
- Gene regulation or immune signaling studied as a molecular or cellular mechanism, including in a disease-related study → biochemistry; attention studied as a psychological process rather than clinical care → psychology.

### Биохимия и молекулярная биология / Biochemistry

`wos-11967.biochemistry`

Молекулярные и клеточные механизмы живых систем, включая молекулярную биологию, секвенирование, метаболизм, иммунологию и генетику.

Molecular and cellular mechanisms of living systems, including molecular biology, sequencing, metabolism, immunology and genetics.

Входят в класс

- gene regulation mechanism
- cellular metabolic pathway
- Immune signaling studied as a cellular mechanism, including in a disease-related study.

Выходят за границы класса

- clinical prescription rather than molecular mechanism
- bulk electrical circuit behavior
- A molecular test evaluated for patient diagnosis rather than the molecular mechanism → medical science.

## Watan-2004

### Культура / Culture

`watan-2004.culture`

Сюда относятся искусство, литература, культурные практики, общие культурные смыслы и наследие. Социальная жизнь относится сюда, когда локальный предмет высказывания — её культурное выражение или смысл, а не просто участие в ней людей.

Art, literature, cultural practices, shared cultural meanings and heritage are included. Social life belongs here when its cultural expression or meaning is the local subject, rather than merely because people participate in it.

Входят в класс

- A critic discusses how a novel uses alternating narrators to portray memory.
- An account explains the symbolic patterns in a community’s traditional weaving.
- A museum describes the artistic features and cultural significance of restored pottery.

Выходят за границы класса

- A survey examines how household composition affects social support: the local subject is Society and education.
- A discussion explains a prayer as an act of worship and an expression of faith: the local subject is Religion.
- A visitor program offers a guided museum visit followed by an evening walking tour: the local subject is Travel and tourism.
- A publisher describes printing costs, sales revenue and investment: these economic aspects belong to Economics.

### Экономика / Economics

`watan-2004.economy`

Сюда относятся производство, рынки, предприятия, деньги и труд в его экономических ролях. Локальным предметом может быть экономическая сторона другой деятельности, например цены или занятость, но это не делает экономическими остальные стороны этой деятельности.

Production, markets, enterprises, money and labor in its economic roles are included. The local subject may be an economic aspect of another activity, such as prices or employment, without making the activity’s other aspects economic.

Входят в класс

- Factories reduce output as demand for their products declines.
- A lender changes interest rates, altering the cost of borrowing for businesses.
- An analysis relates hotel room prices and tourism employment to seasonal demand.

Выходят за границы класса

- A visitor service arranges hotel check-in and a guided excursion: the local subject is Travel and tourism.
- A discussion examines workers’ friendships and social support: the local subject is Society and education.
- A court decides whether a dismissal violated employment law: the legal claim belongs to Politics, law and security.
- A publisher discusses a novel’s narrative voice and imagery: the local subject is Culture.

### Религия / Religion

`watan-2004.religion`

Сюда относятся религиозные верования, практики, институты и смыслы, включая вероучение, богослужение и религиозные толкования поведения. Правовые, культурные или связанные с посещением стороны религиозной среды определяются по собственному локальному предмету, а не становятся религиозными только из-за этой среды.

Religious beliefs, practices, institutions and meanings are included, including doctrine, worship and religious interpretations of conduct. Legal, cultural or visitor aspects of a religious setting follow their own local subjects rather than becoming religious solely through that setting.

Входят в класс

- A teacher explains a doctrine concerning divine mercy and human responsibility.
- Worshippers describe the spiritual meaning of fasting and communal prayer.
- A religious institution discusses its role in teaching faith and conducting worship.

Выходят за границы класса

- A court considers the legal right to practice a religion: the local subject is Politics, law and security.
- An art historian explains the painted patterns and cultural heritage of a place of worship: the local subject is Culture.
- A visitor program explains how to book a guided tour of a religious monument: the local subject is Travel and tourism.
- A study examines social networks among members of a congregation: the social relationships belong to Society and education.

### Спорт / Sport

`watan-2004.sports`

Сюда относятся спортивные дисциплины, соревнования, участники в спортивных ролях и спортивная деятельность. Медицинская помощь, коммерческие сделки и другие стороны, связанные со спортом, определяются по их локальному предмету.

Sporting disciplines, competitions, participants in sporting roles and sporting activity are included. Medical care, commercial transactions or other aspects associated with sport follow their local subjects.

Входят в класс

- A coach changes the defensive formation before a football match.
- A runner improves her race time after practicing pacing and starting technique.
- A referee applies the rules to decide whether a goal should count.

Выходят за границы класса

- A clinician diagnoses a runner’s ligament injury and prescribes rehabilitation: the local subject is Medicine and health.
- A club discusses sponsorship revenue and wage expenditure: the local subject is Economics.
- A lesson examines how peer encouragement affects pupils’ motivation: the local subject is Society and education.
- An engineer explains how a timing sensor detects a passing object: the device and its operation belong to Science and technology.

### Политика, право и безопасность / Politics, law and security

`watan-2004.politics_law_security`

Сюда относятся государственное управление, право, дипломатия, конфликты, общественная и национальная безопасность. Юридическое право, государственное решение или действие в сфере безопасности рассматриваются по собственному локальному смыслу; одна лишь социальная, религиозная, экономическая или техническая среда не устанавливает этот предмет.

Government, law, diplomacy, conflict, public security and national security are included. A legal right, public decision or security action is considered in its own local meaning; a social, religious, economic or technical setting alone does not establish this subject.

Входят в класс

- A legislature debates a proposed law and the limits of executive authority.
- Diplomats negotiate a ceasefire while border forces discuss security arrangements.
- A court reviews whether a restriction infringes the legal right to religious worship.

Выходят за границы класса

- A religious commentary explains worship as a duty grounded in doctrine: the local subject is Religion.
- A study examines migrants’ family ties and social integration: the local subject is Society and education.
- An analysis explains inflation and changes in purchasing power: the local subject is Economics.
- An engineer compares the encryption mechanisms of two communication systems: the technical subject belongs to Science and technology.

### Общество и образование / Society and education

`watan-2004.society_education`

Сюда относятся социальные отношения, группы и поведение, демография, миграция, психологические процессы и образование. Клиническая помощь составляет отдельный предмет; культурное выражение, религиозный смысл, правовой статус или экономическая роль труда определяются по предмету, выраженному локально.

Social relations, groups and behavior, demography, migration, psychological processes and education are included. Clinical care is distinct, and cultural expression, religious meaning, legal status or economic labor follows the subject expressed locally.

Входят в класс

- A survey examines how household composition and migration affect social support.
- A teacher compares ways of teaching reading and assessing pupils’ understanding.
- A study examines attention, memory and motivation during learning.

Выходят за границы класса

- A clinician assesses a patient’s symptoms and selects treatment for an anxiety disorder: the local subject is Medicine and health.
- A discussion explains the symbolic patterns and inherited meanings of traditional weaving: the local subject is Culture.
- A court determines the legal conditions for residence permits: the local subject is Politics, law and security.
- A report examines wages and demand for labor: the local subject is Economics.
- A methods paper compares statistical estimators themselves, rather than the social relationships studied with them: the local subject is Science and technology.

### Медицина и здоровье / Medicine and health

`watan-2004.health`

Сюда относятся здоровье, болезни, профилактика, лечение и уход, включая физическое и психическое здоровье и клиническую практику. Образование в области здоровья и исследования, связанные с медициной, определяются по локальному утверждению: процессы обучения или научные методы могут составлять отдельный предмет по отношению к вопросам здоровья, к которым они обращены.

Health, disease, prevention, treatment and care are included, including physical and mental health and clinical practice. Education about health and research involving medicine follow the local claim: teaching processes or scientific methods can be distinct from the health subject they address.

Входят в класс

- A clinician assesses a patient’s symptoms and selects treatment for an anxiety disorder.
- A public health program explains how vaccination reduces the risk of infection.
- A medical team diagnoses a runner’s ligament injury and plans rehabilitation.

Выходят за границы класса

- A teacher compares classroom exercises for helping students understand a health lesson: the teaching process belongs to Society and education.
- A study examines attention and memory during ordinary learning: the local subject is Society and education.
- A methods paper compares the accuracy of laboratory measuring instruments themselves: the local subject is Science and technology.
- A coach discusses race pacing and starting technique: the sporting activity belongs to Sport.
- An ecological account examines how contamination disrupts food webs: the local subject is Ecology and conservation.

### Наука и технологии / Science and technology

`watan-2004.science_technology`

Сюда относятся научные явления и методы, вычислительная техника и инженерное дело. При пересечении с другим допустимым предметом следует учитывать локальное утверждение о явлении, методе, устройстве или применении; использование научного метода не переносит его предмет на изучаемый объект.

Scientific phenomena and methods, computing and engineering are included. When these intersect with another eligible subject, follow the local claim about the phenomenon, method, device or application; using a scientific method does not transfer its subject to the object studied.

Входят в класс

- An experiment explains how pressure changes the boiling temperature of a liquid.
- An engineer describes how a timing sensor detects a passing object.
- A methods paper compares statistical estimators for bias and explains an algorithm’s computational cost.

Выходят за границы класса

- A clinical team uses a measuring instrument to guide a patient’s treatment: the treatment claim belongs to Medicine and health.
- A teacher examines how pupils learn to read: the learning process belongs to Society and education.
- An ecological study examines how species interactions sustain a wetland food web: the local subject is Ecology and conservation.
- A lender uses a forecasting algorithm to estimate loan defaults: the lending subject belongs to Economics.
- An account explains the artistic imagery of a digital illustration: the artistic subject belongs to Culture.

### Экология и охрана природы / Ecology and conservation

`watan-2004.environment`

Сюда относятся экосистемы, воздействие на окружающую среду и её охрана. Ландшафт или место назначения относятся сюда, когда локальный предмет касается экологических связей, воздействия на среду или охраны природы, а не только пейзажа или привлекательности для посетителей.

Ecosystems, environmental impacts and environmental protection are included. A landscape or destination fits when the local subject concerns ecological relationships, environmental effects or conservation, rather than its scenery or visitor appeal alone.

Входят в класс

- An ecological study explains how species interactions sustain a wetland food web.
- A conservation plan restores nesting habitat and reduces disturbance to wildlife.
- An assessment examines how visitor traffic damages fragile vegetation and proposes protective measures.

Выходят за границы класса

- A travel guide offers a scenic wetland walk and explains where visitors can join a guided tour: the local subject is Travel and tourism.
- A technical account explains how an optical sensor measures light: the device and measurement mechanism belong to Science and technology.
- A clinician explains how exposure to a pollutant affects a patient’s lungs and treatment: the local subject is Medicine and health.
- An account discusses the cultural symbolism of a landscape painting: the local subject is Culture.
- A mountain name used only to locate a meeting is background; its location alone does not express an ecological subject.

### Путешествия и туризм / Travel and tourism

`watan-2004.travel_tourism`

Сюда относятся поездки, туристические направления и маршруты, опыт посетителей, программы и услуги для них, а не география в целом. Экономические, научные, экологические и культурные стороны определяются по их локальному предмету, а простое упоминание места может быть фоновым.

Trips, tourist destinations and routes, visitor experience and visitor programs or services are included, rather than geography as a whole. Economic, scientific, ecological and cultural aspects follow their local subjects, and a bare place reference may be background.

Входят в класс

- A visitor program combines a guided museum visit with an evening walking tour.
- A travel guide offers a scenic wetland walk and explains where visitors can join a guided tour.
- A visitor service explains how to reserve a room, arrange check-in and follow a three-day sightseeing route.

Выходят за границы класса

- An analysis relates hotel room prices and tourism employment to seasonal demand: these economic aspects belong to Economics.
- An assessment examines how visitor traffic damages fragile vegetation: the environmental impact belongs to Ecology and conservation.
- A museum account explains the artistic features and cultural significance of pottery: the local subject is Culture.
- A scientific explanation describes how tectonic forces formed a mountain range: the local subject is Science and technology.
- A city name used only to locate a meeting is background; a location alone does not express travel or a visitor experience.

## RWGT-2026

### Математика и статистика / Mathematics and statistics

`ruwiki-good-thematized-2026.mathematics`

Числа, математические структуры, доказательства и статистические методы как самостоятельные предметы обсуждения; вычислительные устройства и вычислительные технологии относятся к теме «Техника и промышленность».

Numbers, mathematical structures, proofs and statistical methods as subjects in their own right; computing devices and computational technology belong to Technology and industry.

Входят в класс

- The proof establishes that every structure satisfying these axioms has a unique identity element.
- The comparison examines the bias of two statistical estimators.

Выходят за границы класса

- The program stores records in a compressed file: the software design concerns Technology and industry.
- The estimated decline in household borrowing concerns Economics and business, even when obtained with regression.

### Физика / Physics

`ruwiki-good-thematized-2026.physics`

Физические законы, механизмы и механика, включая исследовательские методы и деятельность исследователей в области физики; электроника, рассматриваемая как инженерные устройства, относится к теме «Техника и промышленность».

Physical laws, mechanisms and mechanics, including research methods and researchers in their physical-science roles; electronics discussed as engineered devices belongs to Technology and industry.

Входят в класс

- The oscillation frequency changes as the restoring force increases.
- The experiment tests how an electric field deflects a charged particle.

Выходят за границы класса

- The circuit board connects the memory chips: the engineered device concerns Technology and industry.
- The telescope survey describes the orbits of distant moons: the celestial objects concern Astronomy and space.

### Химия / Chemistry

`ruwiki-good-thematized-2026.chemistry`

Вещества, их состав и свойства, химические реакции и биохимические превращения; организмы и клеточная организация относятся к биологии, а лечение и фармакологическое применение — к медицине и здоровью.

Substances, their composition and properties, chemical reactions and biochemical transformations; organisms and cellular organization concern Biology, while treatment and pharmacological use concern Medicine and health.

Входят в класс

- The catalyst lowers the barrier for the reaction between the dissolved compounds.
- The enzyme converts the substrate into a product through hydrolysis.

Выходят за границы класса

- The cell divides after copying its chromosomes: the cellular process concerns Biology.
- The clinician adjusts the drug dose to reduce adverse effects: the therapeutic use concerns Medicine and health.

### Астрономия и космос / Astronomy and space

`ruwiki-good-thematized-2026.astronomy-space`

Небесные объекты и их свойства, космическая техника, космические полёты и освоение космоса; земная авиация относится к транспорту, а физический закон, обсуждаемый без предмета небесных объектов или космических полётов, — к физике.

Celestial objects and their properties, space technology, spaceflight and the exploration of space; terrestrial aviation concerns Transport, and a physical law discussed without a celestial or spaceflight subject concerns Physics.

Входят в класс

- The moon follows an eccentric orbit around the planet.
- The spacecraft uses a guidance system to enter its transfer orbit.

Выходят за границы класса

- The airliner carries passengers between inland airports: the aviation service concerns Transport.
- The laboratory demonstration measures the force between two charged spheres: the physical mechanism concerns Physics.

### Науки о Земле / Earth science

`ruwiki-good-thematized-2026.earth-science`

Геология, климат, гидрологические процессы и пещеры как предметы наук о Земле; описание отдельного водного объекта как места относится к географии и местам, а экологические связи, охрана природы и земледелие — к экологии и сельскому хозяйству.

Geology, climate, hydrological processes and caves as Earth-science subjects; description of an individual water body as a place concerns Geography and places, while ecological relationships, conservation and farming concern Environment and agriculture.

Входят в класс

- Groundwater dissolves limestone and enlarges the cave passages.
- The analysis explains how seasonal rainfall changes runoff and long-term river discharge.

Выходят за границы класса

- The lake lies north of the town and has several named bays: the description of a water body concerns Geography and places.
- Restoring the wetland protects nesting habitat: the conservation subject concerns Environment and agriculture.

### География и места / Geography and places

`ruwiki-good-thematized-2026.geography`

Территории, поселения, природные объекты и водоёмы как места, путешествия и топонимика, включая историю и этимологию географических названий; отдельные здания относятся к архитектуре и сооружениям, а геологические, климатические и гидрологические процессы — к наукам о Земле.

Territories, settlements, natural features and water bodies as places, travel and toponymy, including the history and etymology of geographical names; individual buildings concern Architecture and structures, and geological, climatic and hydrological processes concern Earth science.

Входят в класс

- The travel account describes a chain of villages along the eastern shore of a lake.
- The account traces how the river acquired its name from an older expression for a winding channel.

Выходят за границы класса

- Groundwater dissolves limestone to form underground passages: the process concerns Earth science.
- The analysis compares case endings across several dialects: the linguistic system concerns Language and linguistics.
- The hall has a vaulted roof supported by stone piers: the building design concerns Architecture and structures.

### Биология / Biology

`ruwiki-good-thematized-2026.biology`

Организмы, клетки, общая физиология, эволюция и палеонтология; химические и биохимические превращения как реакции относятся к химии, лечение — к медицине и здоровью, а прикладное земледелие — к экологии и сельскому хозяйству.

Organisms, cells, general physiology, evolution and paleontology; chemical and biochemical transformations as reactions concern Chemistry, treatment concerns Medicine and health, and applied farming concerns Environment and agriculture.

Входят в класс

- The fossil limb reveals an evolutionary change in locomotion.
- The cell divides after copying its chromosomes.
- The animal maintains body temperature by changing blood flow near the skin.

Выходят за границы класса

- The enzyme catalyzes hydrolysis of the substrate: the biochemical reaction concerns Chemistry.
- A veterinarian treats the infection with a carefully adjusted dose: the clinical treatment concerns Medicine and health.
- The grower changes sowing depth to improve the harvest: the farming practice concerns Environment and agriculture.

### Медицина и здоровье / Medicine and health

`ruwiki-good-thematized-2026.health`

Лечение, фармакология, ветеринария и медицинские профессии в их роли в оказании медицинской помощи; общая физиология относится к биологии, а состав или реакция вещества без терапевтического предмета — к химии.

Treatment, pharmacology, veterinary medicine and medical professions in their health-care roles; general physiology concerns Biology, and the composition or reaction of a substance without a therapeutic subject concerns Chemistry.

Входят в класс

- The veterinarian selects a treatment for the animal’s infected wound.
- The pharmacist checks the dose and possible interactions before dispensing the medicine.

Выходят за границы класса

- The animal regulates body temperature through changes in blood flow: the general physiological function concerns Biology.
- The dissolved compound reacts with an acid to release gas: the chemical reaction concerns Chemistry.

### Экология и сельское хозяйство / Environment and agriculture

`ruwiki-good-thematized-2026.environment-agriculture`

Экологические связи, охрана природы и сельскохозяйственные занятия; систематика организмов относится к биологии, механизмы систем Земли — к наукам о Земле, а приготовление или употребление пищи — к еде и гастрономии.

Ecological relationships, environmental protection and agricultural activities; organism taxonomy concerns Biology, Earth-system mechanisms concern Earth science, and preparation or consumption of food concerns Food and gastronomy.

Входят в класс

- Restoring the wetland creates feeding habitat and reduces pressure on nesting birds.
- The farmer rotates crops and adjusts irrigation to maintain productive soil.

Выходят за границы класса

- The species is assigned to a genus by its skeletal traits: the taxonomy concerns Biology.
- The model explains how rainfall generates runoff: the hydrological process concerns Earth science.
- The cook simmers the harvested beans with herbs: the preparation concerns Food and gastronomy.

### История и археология / History and archaeology

`ruwiki-good-thematized-2026.history-archaeology`

Прошлые общества и их историческое развитие, археология, династии и исторические коллекции, включая коллекционирование монет; военное дело и современная политика являются отдельными предметами, а дата сама по себе не выражает историческую тему.

Past societies and their historical development, archaeology, dynasties and historical collections, including coin collecting; military affairs and contemporary politics are separate subjects, and a date alone does not express history.

Входят в класс

- The excavated pottery reveals how the settlement’s trading practices changed across successive periods.
- The collection groups old coins by dynasty and archaeological origin.

Выходят за границы класса

- The battalion reorganized its defensive positions: the military operation concerns Military affairs and security.
- The legislature defines the powers of the cabinet: the political institution concerns Politics and law.
- The note gives only a meeting date, which is background rather than a historical subject.

### Военное дело и безопасность / Military affairs and security

`ruwiki-good-thematized-2026.military-security`

Войны, вооружения, вооружённые силы и военная служба, включая деятельность людей в специально военных ролях; гражданский транспорт относится к транспорту, а общая государственная или правовая деятельность — к политике и праву.

Wars, weapons, armed forces and military service, including people in their specifically military roles; civilian transport concerns Transport, and general government or legal activity concerns Politics and law.

Входят в класс

- The commander deployed the battalion to defend the supply route.
- The warship’s armament was redesigned for naval combat.

Выходят за границы класса

- The passenger ferry connects two coastal towns: the civilian service concerns Transport.
- The constitutional court reviews a statute: the legal institution concerns Politics and law.
- The excavated settlement shows changing household customs: the past society concerns History and archaeology.

### Политика и право / Politics and law

`ruwiki-good-thematized-2026.politics-law`

Государственное управление, право и политическая деятельность, включая деятельность людей в политических или правовых ролях; общая биография или неопределённая связь с преступностью сами по себе не устанавливают эту тему.

Government, law and political activity, including people acting in political or legal roles; a general biography or an unspecified association with crime does not by itself establish this subject.

Входят в класс

- The legislature defines the powers of the cabinet.
- The court interprets the statute governing appeals.

Выходят за границы класса

- The commander orders the battalion to withdraw: the military action concerns Military affairs and security.
- The excavation traces the growth of a dynastic settlement: the historical development concerns History and archaeology.
- The sentence merely says that a person was born nearby, without political or legal content; the reference is background.

### Экономика и бизнес / Economics and business

`ruwiki-good-thematized-2026.economy-business`

Экономические процессы, предприятия, предпринимательство и деньги как экономические или деловые предметы; коллекционирование монет как исторических объектов относится к истории и археологии.

Economic processes, enterprises, entrepreneurship and money as economic or business subjects; collecting coins as historical objects concerns History and archaeology.

Входят в класс

- The enterprise raises its selling price after production costs increase.
- The lender changes interest rates on business loans.

Выходят за границы класса

- The collector arranges ancient coins by dynasty: the historical collection concerns History and archaeology.
- The comparison studies the bias of an estimator: the statistical method concerns Mathematics and statistics, even if loan data supplied the measurements.

### Философия / Philosophy

`ruwiki-good-thematized-2026.philosophy`

Философские идеи, аргументы и интеллектуальная деятельность философов; религиозные верования, богослужение и институты относятся к религии и мифологии, когда локальным предметом являются они, а не философское рассуждение.

Philosophical ideas, arguments and the intellectual work of philosophers; religious beliefs, worship and institutions concern Religion and mythology when those, rather than philosophical reasoning, are the local subject.

Входят в класс

- The argument asks whether moral obligations can be justified independently of personal desires.
- The philosopher distinguishes knowledge from a belief that happens to be true.

Выходят за границы класса

- The congregation performs a ritual invoking a deity: the worship concerns Religion and mythology.
- The account explains a shrine’s role in a sacred myth: the religious meaning concerns Religion and mythology.

### Религия и мифология / Religion and mythology

`ruwiki-good-thematized-2026.religion-mythology`

Верования, религиозные институты, мифы, культовые здания в их религиозном значении и религиозные деятели в их религиозных ролях; философские аргументы относятся к философии, а проектирование или строительство культовых зданий — к архитектуре и сооружениям.

Beliefs, religious institutions, myths, worship buildings in their religious significance and religious figures in their religious roles; philosophical arguments concern Philosophy and the design or construction of worship buildings concerns Architecture and structures.

Входят в класс

- The congregation performs a ritual invoking a deity.
- The shrine houses an object revered in the community’s creation myth.

Выходят за границы класса

- The argument asks whether moral duties follow from reason: the philosophical reasoning concerns Philosophy.
- The shrine’s roof rests on intersecting stone vaults: the structural design concerns Architecture and structures.

### Язык и лингвистика / Language and linguistics

`ruwiki-good-thematized-2026.language`

Языки, системы письма, языковые выражения и деятельность исследователей языка в области лингвистики; литературные произведения относятся к литературе, а история и этимология географических названий — к географии и местам.

Languages, writing systems, linguistic expressions and language researchers in their linguistic work; literary works concern Literature, while the history and etymology of geographical names concern Geography and places.

Входят в класс

- The dialect marks plural nouns with a suffix absent from the neighboring variety.
- The writing system represents consonants with separate signs.

Выходят за границы класса

- The critic analyzes the narrator’s role in a novel: the work concerns Literature.
- The account traces the origin of the river’s name in an older expression: the toponymy concerns Geography and places.

### Литература / Literature

`ruwiki-good-thematized-2026.literature`

Литературные и документальные тексты, комиксы и деятельность писателей в работе с текстами; экранизации относятся к кино, телевидению и анимации, а языковые системы — к языку и лингвистике.

Literary and documentary texts, comics and writers in their work with texts; screen adaptations concern Film, television and animation, and linguistic systems concern Language and linguistics.

Входят в класс

- The novel alternates between two narrators with conflicting accounts.
- The comic develops its story through the arrangement of panels and dialogue.
- The documentary essay combines personal testimony with an account of village life.

Выходят за границы класса

- The director adapts the novel through camera movement and editing: the screen work concerns Film, television and animation.
- The analysis explains how a suffix marks plural nouns: the language system concerns Language and linguistics.
- The newsroom verifies a source before publication: the journalistic practice concerns Media and communication.

### Изобразительное и сценическое искусство / Visual and performing arts

`ruwiki-good-thematized-2026.visual-performing-arts`

Живопись, графика, скульптура, фотография, театр и танец как художественные практики и произведения; кино, музыка и архитектура являются отдельными предметами.

Painting, graphic art, sculpture, photography, theatre and dance as artistic practices and works; film, music and architecture are separate subjects.

Входят в класс

- The sculptor shapes the figure to emphasize the tension of its pose.
- The stage production uses gesture and choreography to develop the conflict.
- The photograph frames a solitary figure against a sharply lit wall.

Выходят за границы класса

- The director cuts between close-ups in a screen adaptation: the screen technique concerns Film, television and animation.
- The composer develops the melody through harmonic variation: the composition concerns Music.
- The hall’s columns support a vaulted roof: the structural design concerns Architecture and structures.

### Архитектура и сооружения / Architecture and structures

`ruwiki-good-thematized-2026.architecture`

Архитектура, проектирование, строительство и конструктивные особенности зданий, общественных и инженерных сооружений; культовые здания в их религиозном значении относятся к религии и мифологии, а спортивная деятельность — к спорту.

Architecture and the design, construction and structural features of buildings, public structures and engineering structures; worship buildings in their religious significance concern Religion and mythology, and sporting activity concerns Sport.

Входят в класс

- The shrine’s roof rests on intersecting stone vaults.
- The stadium’s cantilevered roof shelters the stands without blocking sightlines.
- The bridge transfers its load through an arch to the foundations.

Выходят за границы класса

- The shrine houses an object revered in a creation myth: the sacred significance concerns Religion and mythology.
- The team wins the final after scoring in extra time: the competition concerns Sport.
- The town lies beside a wide river: the place description concerns Geography and places.

### Кино, телевидение и анимация / Film, television and animation

`ruwiki-good-thematized-2026.film-television-animation`

Экранные произведения, их создание и деятельность профессионалов экранного производства, включая кино, телевидение и анимацию; комиксы как тексты относятся к литературе, а журналистика или распространение информации через СМИ — к медиа и коммуникации.

Screen works, their creation and professionals in screen production, including film, television and animation; comics as texts concern Literature, and journalism or media dissemination concerns Media and communication.

Входят в класс

- The director cuts between close-ups to adapt the novel’s confrontation for the screen.
- The animator changes the spacing of drawings to make the movement seem heavier.

Выходят за границы класса

- The comic develops its story through panels and dialogue: the text concerns Literature.
- The newsroom checks a witness’s account before broadcasting it: the journalism concerns Media and communication.
- The stage actors use gestures before a live audience: the theatrical performance concerns Visual and performing arts.

### Музыка / Music

`ruwiki-good-thematized-2026.music`

Музыкальные произведения, их исполнение, деятельность музыкальных исполнителей и коллективов в области музыки; театр, рассматриваемый через актёрскую игру или постановку, а не музыку, относится к изобразительному и сценическому искусству.

Musical works, their performance, musical performers and ensembles in their musical activity; theatre considered through acting or staging rather than music concerns Visual and performing arts.

Входят в класс

- The composer develops the melody through harmonic variation.
- The ensemble adjusts its phrasing to coordinate the final cadence.

Выходят за границы класса

- The stage actors use posture and gesture to reveal the conflict: the theatrical performance concerns Visual and performing arts.
- The editor cuts the film between two viewpoints: the screen construction concerns Film, television and animation.

### Игры / Games

`ruwiki-good-thematized-2026.games`

Компьютерные и настольные игры, их жанры и индустрия; спортивные соревнования относятся к спорту, а вычислительные механизмы, обсуждаемые независимо от игрового проектирования или игры, — к технике и промышленности.

Computer and tabletop games, their genres and their industry; sporting competitions concern Sport, while computing mechanisms discussed independently of game design or play concern Technology and industry.

Входят в класс

- The tabletop game lets each player trade resources before moving a piece.
- The studio changes the computer game’s progression system to reward exploration.

Выходят за границы класса

- The sprinter wins the race with a faster final acceleration: the competition concerns Sport.
- The analysis proves a bound on an encryption algorithm: the computational method concerns Technology and industry.
- The animated film uses drawn frames to create movement: the screen work concerns Film, television and animation.

### Спорт / Sport

`ruwiki-good-thematized-2026.sport`

Спортивные соревнования, дисциплины, спортсмены и спортивные роли; проектирование и строительство спортивных зданий относятся к архитектуре и сооружениям, а компьютерные и настольные игры как игры — к играм.

Sporting competitions, disciplines, athletes and sporting roles; the design and construction of sporting buildings concern Architecture and structures, while computer and tabletop games as games concern Games.

Входят в класс

- The sprinter wins the race with a faster final acceleration.
- The coach changes the team’s defensive formation before the final.

Выходят за границы класса

- The stadium’s cantilevered roof shelters the stands: the structural design concerns Architecture and structures.
- The tabletop game lets players exchange resources before moving pieces: the game rules concern Games.

### Медиа и коммуникация / Media and communication

`ruwiki-good-thematized-2026.media-communication`

СМИ, журналистика и интернет-мемы как формы и практики публичной коммуникации; телевидение, рассматриваемое как экранное искусство, относится к кино, телевидению и анимации, а аппаратура или протоколы связи — к технике и промышленности.

Mass media, journalism and internet memes as forms and practices of public communication; television discussed as screen art concerns Film, television and animation, and communication hardware or protocols concern Technology and industry.

Входят в класс

- The newsroom verifies a witness’s account before broadcasting the report.
- Users circulate altered versions of a humorous image until it becomes an internet meme.

Выходят за границы класса

- The director uses camera movement to develop a television drama’s conflict: the screen art concerns Film, television and animation.
- The network protocol divides data into packets: the communication technology concerns Technology and industry.
- The essay develops a narrator through a sequence of memories: the text concerns Literature.

### Еда и гастрономия / Food and gastronomy

`ruwiki-good-thematized-2026.food`

Блюда, напитки, кулинарные ингредиенты и гастрономические практики; сельскохозяйственное производство относится к экологии и сельскому хозяйству, а реакция вещества, рассматриваемая химически, — к химии.

Dishes, drinks, culinary ingredients and gastronomic practices; agricultural production concerns Environment and agriculture, while a substance’s reaction discussed chemically concerns Chemistry.

Входят в класс

- The cook simmers the beans with herbs before serving the stew.
- The tasting compares how roasting changes the flavor of the drink.

Выходят за границы класса

- The farmer adjusts irrigation to improve the bean harvest: the cultivation concerns Environment and agriculture.
- The analysis explains oxidation as electron transfer between reactants: the reaction concerns Chemistry.

### Техника и промышленность / Technology and industry

`ruwiki-good-thematized-2026.technology`

Инженерия, вычислительная техника, программирование, теоретические вычислительные, информационные и криптографические методы, связь, энергетика и промышленность; вооружения, транспорт и космическая техника относятся к соответствующим предметным областям, а не к общей инженерии.

Engineering, computing equipment, programming, theoretical computational, information-theoretic and cryptographic methods, telecommunications, energy technology and industry; weapons, transport and space technology concern their respective subjects rather than general engineering.

Входят в класс

- The program compresses records before storing them in a file.
- The analysis compares the complexity and security of two encryption algorithms.
- The circuit board connects the memory chips to the processor.
- The network protocol divides data into packets for transmission.

Выходят за границы класса

- The experiment measures the force between charged spheres: the physical law concerns Physics.
- The spacecraft adjusts its trajectory for orbital insertion: the space technology concerns Astronomy and space.
- The warship’s armament is redesigned for naval combat: the weaponry concerns Military affairs and security.
- The passenger ferry connects coastal towns: the transport service concerns Transport.
- The study compares the bias of statistical estimators: the statistical method concerns Mathematics and statistics.

### Транспорт / Transport

`ruwiki-good-thematized-2026.transport`

Гражданская авиация, суда, дороги и перевозки; суда, рассматриваемые в военной роли, относятся к военному делу и безопасности, а космические полёты — к астрономии и космосу.

Civilian aviation, vessels, roads and transport services; vessels discussed in a military role concern Military affairs and security, and spaceflight concerns Astronomy and space.

Входят в класс

- The passenger ferry connects two coastal towns.
- The road network carries freight between the port and inland warehouses.
- The airliner carries passengers between inland airports.

Выходят за границы класса

- The warship deploys its weapons to defend a naval formation: the military role concerns Military affairs and security.
- The spacecraft enters a transfer orbit: the spaceflight concerns Astronomy and space.
- The bridge transfers its load through an arch to its foundations: the structural design concerns Architecture and structures.

### Общество и образование / Society and education

`ruwiki-good-thematized-2026.social-sciences-education`

Психология, этнография, востоковедение и образование как содержательные предметы; общее упоминание культуры или общества не устанавливает эту тему, а изучаемый объект или исследовательский метод сохраняет собственный локально выраженный предмет.

Psychology, ethnography, Oriental studies and education as substantive subjects; a general reference to culture or society does not establish this class, and a studied object or a research method retains its own locally expressed subject.

Входят в класс

- The psychologist examines how working memory changes during a demanding attention task.
- The ethnographic account compares household customs and patterns of kinship.
- The course teaches pupils to revise an argument after receiving feedback.
- The discussion examines the scope and research traditions of Oriental studies.

Выходят за границы класса

- The comparison studies the bias of a statistical estimator: the method concerns Mathematics and statistics.
- The lesson’s example explains a chemical reaction: the reaction itself concerns Chemistry.
- The account describes an ancient dynasty’s succession: the historical development concerns History and archaeology.
- The sentence merely calls an event important for society, without a substantive social-science or educational subject.
