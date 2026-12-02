"""Gera o relatório técnico do projeto CUFS CNN em conformidade com normas ABNT."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, StyleSheet1
from reportlab.lib.units import cm
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (
    BaseDocTemplate,
    Flowable,
    Frame,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

PAGE_WIDTH, PAGE_HEIGHT = A4
TEXT_WIDTH = PAGE_WIDTH - 3.0 * cm - 2.0 * cm  # 16.0 cm útil em A4 (3 cm esq, 2 cm dir)


class ABNTReportTemplate(BaseDocTemplate):
    """Template ABNT com numeração arábica no canto superior direito a partir do texto."""

    def __init__(self, filename: str, **kwargs: Any) -> None:
        super().__init__(filename, **kwargs)
        self.textual_started = False
        frame = Frame(
            3.0 * cm,
            2.0 * cm,
            TEXT_WIDTH,
            PAGE_HEIGHT - 3.0 * cm - 2.0 * cm,
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
            id="abnt_frame",
        )
        self.addPageTemplates(
            [
                PageTemplate(id="pretextual", frames=[frame], onPage=self._draw_pretextual),
                PageTemplate(id="textual", frames=[frame], onPage=self._draw_textual),
            ]
        )

    @staticmethod
    def _draw_pretextual(canvas: Canvas, doc: BaseDocTemplate) -> None:
        _ = (canvas, doc)

    @staticmethod
    def _draw_textual(canvas: Canvas, doc: BaseDocTemplate) -> None:
        canvas.saveState()
        canvas.setFont("Times-Roman", 10)
        # ABNT NBR 14724: numeração no canto superior direito a 2 cm da borda superior e direita.
        canvas.drawRightString(PAGE_WIDTH - 2.0 * cm, PAGE_HEIGHT - 2.0 * cm, str(doc.page))
        canvas.restoreState()

    def afterFlowable(self, flowable: Flowable) -> None:
        """Registra títulos primários e secundários para preenchimento automático do Sumário."""
        if isinstance(flowable, Paragraph):
            style_name = flowable.style.name
            text = flowable.getPlainText()
            if style_name == "ABNTHeading1":
                self.notify("TOCEntry", (0, text, self.page))
            elif style_name == "ABNTHeading2":
                self.notify("TOCEntry", (1, text, self.page))
            elif style_name == "ABNTHeadingUnnumbered" and text == "REFERÊNCIAS":
                self.notify("TOCEntry", (0, text, self.page))


def _build_styles() -> StyleSheet1:
    styles = StyleSheet1()
    styles.add(
        ParagraphStyle(
            name="ABNTBody",
            fontName="Times-Roman",
            fontSize=12,
            leading=18,
            alignment=TA_JUSTIFY,
            firstLineIndent=1.25 * cm,
            spaceAfter=4,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ABNTBodyNoIndent",
            parent=styles["ABNTBody"],
            firstLineIndent=0,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ABNTAbstract",
            fontName="Times-Roman",
            fontSize=12,
            leading=14.4,
            alignment=TA_JUSTIFY,
            firstLineIndent=0,
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ABNTHeading1",
            fontName="Times-Bold",
            fontSize=12,
            leading=18,
            alignment=TA_LEFT,
            spaceBefore=14,
            spaceAfter=8,
            keepWithNext=True,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ABNTHeading2",
            fontName="Times-Bold",
            fontSize=12,
            leading=18,
            alignment=TA_LEFT,
            spaceBefore=10,
            spaceAfter=6,
            keepWithNext=True,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ABNTHeadingUnnumbered",
            fontName="Times-Bold",
            fontSize=12,
            leading=18,
            alignment=TA_CENTER,
            spaceBefore=0,
            spaceAfter=14,
            keepWithNext=True,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ABNTCoverInst",
            fontName="Times-Bold",
            fontSize=12,
            leading=16,
            alignment=TA_CENTER,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ABNTCoverMeta",
            fontName="Times-Roman",
            fontSize=12,
            leading=16,
            alignment=TA_CENTER,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ABNTCoverTitle",
            fontName="Times-Bold",
            fontSize=14,
            leading=20,
            alignment=TA_CENTER,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ABNTCaption",
            fontName="Times-Bold",
            fontSize=10,
            leading=13,
            alignment=TA_LEFT,
            spaceBefore=8,
            spaceAfter=4,
            keepWithNext=True,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ABNTSource",
            fontName="Times-Roman",
            fontSize=10,
            leading=13,
            alignment=TA_LEFT,
            spaceBefore=4,
            spaceAfter=10,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ABNTTableCell",
            fontName="Times-Roman",
            fontSize=10,
            leading=12.5,
            alignment=TA_LEFT,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ABNTTableHeader",
            fontName="Times-Bold",
            fontSize=10,
            leading=12.5,
            alignment=TA_LEFT,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ABNTReference",
            fontName="Times-Roman",
            fontSize=12,
            leading=14.4,
            alignment=TA_LEFT,
            spaceAfter=8,
        )
    )
    return styles


def _abnt_table(
    caption: str,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    source: str,
    styles: StyleSheet1,
) -> KeepTogether:
    """Constrói tabela com bordas abertas nas laterais conforme padrão ABNT/IBGE."""
    header_cells = [Paragraph(h, styles["ABNTTableHeader"]) for h in headers]
    body_rows = [[Paragraph(cell, styles["ABNTTableCell"]) for cell in row] for row in rows]
    table = Table([header_cells, *body_rows], colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("LINEABOVE", (0, 0), (-1, 0), 1.0, colors.black),
                ("LINEBELOW", (0, 0), (-1, 0), 0.75, colors.black),
                ("LINEBELOW", (0, -1), (-1, -1), 1.0, colors.black),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return KeepTogether(
        [
            Paragraph(caption, styles["ABNTCaption"]),
            table,
            Paragraph(source, styles["ABNTSource"]),
        ]
    )


def _next_template_switch(template_id: str) -> Flowable:
    from reportlab.platypus import NextPageTemplate

    return NextPageTemplate(template_id)


def _build_story(styles: StyleSheet1) -> list[Flowable]:
    story: list[Flowable] = []

    # ------------------------------------------------------------------
    # CAPA / FOLHA DE ROSTO
    # ------------------------------------------------------------------
    story.append(Paragraph("RESIDÊNCIA DE SOFTWARE TIC 36 (RESTIC36)", styles["ABNTCoverInst"]))
    story.append(
        Paragraph(
            "CEPEDI • SOFTEX • MCTI — Trilha de Ciência de Dados",
            styles["ABNTCoverMeta"],
        )
    )
    story.append(Spacer(1, 3.2 * cm))
    story.append(Paragraph("Maick Vieira Alves", styles["ABNTCoverMeta"]))
    story.append(Paragraph("Willian Rullian Ferreira dos Anjos", styles["ABNTCoverMeta"]))
    story.append(Spacer(1, 3.8 * cm))
    story.append(
        Paragraph(
            "CLASSIFICAÇÃO BINÁRIA DE IMAGENS FACIAIS COM REDES NEURAIS "
            "CONVOLUCIONAIS NO DATASET CUHK FACE SKETCH DATABASE (CUFS)",
            styles["ABNTCoverTitle"],
        )
    )
    story.append(Spacer(1, 0.8 * cm))
    story.append(Paragraph("Relatório Técnico", styles["ABNTCoverMeta"]))
    story.append(Spacer(1, 6.2 * cm))
    story.append(Paragraph("Vitória da Conquista – BA", styles["ABNTCoverMeta"]))
    story.append(Paragraph("2026", styles["ABNTCoverMeta"]))
    story.append(PageBreak())

    # ------------------------------------------------------------------
    # RESUMO (ABNT NBR 6028)
    # ------------------------------------------------------------------
    story.append(Paragraph("RESUMO", styles["ABNTHeadingUnnumbered"]))
    story.append(
        Paragraph(
            "Este relatório técnico apresenta o desenvolvimento, a arquitetura e a análise "
            "metodológica de um sistema de classificação binária de imagens faciais (masculino "
            "e feminino) aplicado ao conjunto de dados <i>CUHK Face Sketch Database</i> (CUFS). "
            "Iniciado originalmente no âmbito da Residência de Software TIC 36 (RESTIC36 — "
            "Trilha de Ciência de Dados, executada pelo CEPEDI com coordenação da SOFTEX e "
            "apoio do MCTI), o projeto é mantido de forma contínua em Python modular com "
            "TensorFlow/Keras, oferecendo execução reprodutível via linha de comando (CLI) e "
            "ambiente interativo em máquina virtual com JupyterLab/Docker. O pipeline contempla "
            "auditoria automática de rótulos, redimensionamento para 250 × 200 pixels em RGB "
            "normalizado no intervalo [0, 1], divisão estratificada em treinamento (60%), "
            "validação (20%) e teste (20%) com semente fixa (<i>seed</i> = 23) e "
            "<i>oversampling</i> restrito exclusivamente ao conjunto de treinamento para evitar "
            "vazamento de dados. A Rede Neural Convolucional (CNN) personalizada possui três "
            "blocos convolucionais (32, 64 e 128 filtros 3 × 3), camada de <i>Global Average "
            "Pooling</i>, camada densa com 64 unidades, <i>Dropout</i> (0,5) e saída sigmoide "
            "com 101.569 parâmetros treináveis. A avaliação emprega calibração de limiar "
            "ótimo pelo índice de Youden na validação e métricas ROC-AUC, precisão, "
            "<i>recall</i>, F1-Score e matriz de confusão no conjunto de teste.",
            styles["ABNTAbstract"],
        )
    )
    story.append(
        Paragraph(
            "<b>Palavras-chave:</b> Redes Neurais Convolucionais. Visão Computacional. "
            "Classificação Binária. CUFS. Ciência de Dados.",
            styles["ABNTAbstract"],
        )
    )
    story.append(PageBreak())

    # ------------------------------------------------------------------
    # SUMÁRIO (ABNT NBR 6027)
    # ------------------------------------------------------------------
    story.append(Paragraph("SUMÁRIO", styles["ABNTHeadingUnnumbered"]))
    toc = TableOfContents()
    toc.dotsMinLevel = 0
    toc.levelStyles = [
        ParagraphStyle(
            name="TOCHeading0",
            fontName="Times-Bold",
            fontSize=12,
            leading=16,
            leftIndent=0,
            firstLineIndent=0,
            spaceBefore=4,
            spaceAfter=2,
        ),
        ParagraphStyle(
            name="TOCHeading1",
            fontName="Times-Roman",
            fontSize=12,
            leading=16,
            leftIndent=0.8 * cm,
            firstLineIndent=0,
            spaceBefore=1,
            spaceAfter=1,
        ),
    ]
    story.append(toc)
    story.append(_next_template_switch("textual"))
    story.append(PageBreak())

    # ------------------------------------------------------------------
    # 1 INTRODUÇÃO
    # ------------------------------------------------------------------
    story.append(Paragraph("1 INTRODUÇÃO", styles["ABNTHeading1"]))
    story.append(
        Paragraph(
            "A classificação automática de imagens é uma das tarefas centrais da visão "
            "computacional, com aplicações diretas em sistemas de segurança, verificação de "
            "identidade, organização de acervos digitais e interfaces inteligentes. Ao contrário "
            "de abordagens clássicas baseadas em descritores manuais de textura ou geometria, "
            "as Redes Neurais Convolucionais (<i>Convolutional Neural Networks</i> — CNNs) "
            "aprendem representações espaciais hierárquicas diretamente a partir dos pixels "
            "de entrada, extraindo bordas locais nas camadas iniciais e padrões semânticos "
            "globais nas camadas mais profundas.",
            styles["ABNTBody"],
        )
    )
    story.append(
        Paragraph(
            "Neste projeto, desenvolvido inicialmente durante a Residência de Software TIC 36 "
            "(RESTIC36 — Trilha de Ciência de Dados, executada pelo CEPEDI em parceria com "
            "SOFTEX e MCTI) e mantido continuamente atualizado, investiga-se a classificação "
            "binária de imagens faciais segundo o sexo biológico (0 = Masculino; 1 = Feminino) "
            "no conjunto público <i>CUHK Face Sketch Database</i> (CUFS). O cenário oferece "
            "desafios relevantes para treinamento supervisionado a partir do zero, como número "
            "reduzido de amostras rotuladas, desbalanceamento entre classes e variações sutis "
            "de iluminação e expressão facial.",
            styles["ABNTBody"],
        )
    )
    story.append(
        Paragraph(
            "Além da modelagem preditiva, o trabalho consolida boas práticas de engenharia de "
            "<i>Machine Learning</i>, estruturando o código em pacote Python testável, "
            "auditando integridade de rótulos, eliminando fontes de vazamento de dados entre "
            "partições e disponibilizando interfaces padronizadas tanto para execução local via "
            "linha de comando quanto para execução remota em máquinas virtuais (VM) com "
            "JupyterLab e contêineres Docker.",
            styles["ABNTBody"],
        )
    )

    # ------------------------------------------------------------------
    # 2 FUNDAMENTAÇÃO E PREPARAÇÃO DOS DADOS
    # ------------------------------------------------------------------
    story.append(Paragraph("2 FUNDAMENTAÇÃO E PREPARAÇÃO DOS DADOS", styles["ABNTHeading1"]))
    story.append(
        Paragraph("2.1 Caracterização e Auditoria do Dataset CUFS", styles["ABNTHeading2"])
    )
    story.append(
        Paragraph(
            "O conjunto de dados utilizado deriva da base fotográfica do CUFS disponibilizada "
            "no Kaggle (<i>arbazkhan971/cuhk-face-sketch-database-cufs</i>), composta por 188 "
            "retratos frontais no diretório de imagens. Os rótulos binários versionados no "
            "repositório (<i>data/labels.csv</i>) reúnem 170 imagens anotadas manualmente com "
            "identificadores únicos, distribuídas em 116 registros da classe Masculino "
            "(rótulo 0) e 54 registros da classe Feminino (rótulo 1), evidenciando um "
            "desbalanceamento aproximado de 2,15 : 1.",
            styles["ABNTBody"],
        )
    )
    story.append(
        Paragraph(
            "O módulo de auditoria automática (<i>validate_dataset</i>) verifica a existência "
            "física de todos os arquivos referenciados, impede registros duplicados no CSV e "
            "sinaliza possíveis inconsistências entre o prefixo nominal dos arquivos do CUFS "
            "(<i>m*</i> para masculino e <i>f*</i> para feminino) e o rótulo anotado. Na "
            "auditoria do conjunto atual, foram identificados 3 casos de divergência entre "
            "prefixo e rótulo (<i>m-073-01.jpg</i> e <i>m-034-01.jpg</i> rotulados como 1; "
            "<i>f-017-01.jpg</i> rotulado como 0), mantidos sob registro explícito de aviso "
            "para transparência e rastreabilidade experimental.",
            styles["ABNTBody"],
        )
    )
    story.append(
        _abnt_table(
            caption=(
                "Tabela 1 – Caracterização e auditoria do conjunto de rótulos (data/labels.csv)."
            ),
            headers=["Indicador", "Quantidade", "Proporção / Observação"],
            rows=[
                [
                    "Total de imagens no diretório CUFS (photos/)",
                    "188",
                    "18 imagens sem rótulo no CSV",
                ],
                ["Registros válidos e únicos em data/labels.csv", "170", "0 arquivos duplicados"],
                ["Classe Masculino (rótulo 0)", "116", "68,2% das amostras rotuladas"],
                ["Classe Feminino (rótulo 1)", "54", "31,8% das amostras rotuladas"],
                [
                    "Desvios prefixo vs. rótulo sinalizados",
                    "3",
                    "m-073-01.jpg, m-034-01.jpg (1); f-017-01.jpg (0)",
                ],
            ],
            col_widths=[7.2 * cm, 2.5 * cm, 6.3 * cm],
            source=(
                "Fonte: Elaborada pelos autores a partir da auditoria de data/labels.csv (2026)."
            ),
            styles=styles,
        )
    )

    story.append(
        Paragraph(
            "2.2 Pré-processamento, Divisão Estratificada e Balanceamento",
            styles["ABNTHeading2"],
        )
    )
    story.append(
        Paragraph(
            "Cada imagem é carregada via biblioteca <i>Pillow</i> no espaço de cores RGB, "
            "redimensionada por interpolação bilinear para a resolução fixa de 250 × 200 "
            "pixels (altura × largura, resultando no tensor de entrada 250 × 200 × 3) e "
            "normalizada em ponto flutuante (<i>float32</i>) para o intervalo [0, 1] pela "
            "divisão por 255,0. Essa padronização reduz a variância de escala numérica e "
            "favorece a estabilidade dos gradientes durante a otimização.",
            styles["ABNTBody"],
        )
    )
    story.append(
        Paragraph(
            "Para garantir avaliação isenta de viés, a divisão dos 170 exemplos rotulados "
            "precede qualquer técnica de reamostragem. O particionamento estratificado em duas "
            "etapas (<i>split_dataframe</i>, com <i>random_state</i> = 23) separa 60% das "
            "amostras para treinamento, 20% para validação e 20% para teste, preservando a "
            "proporção original entre classes em cada subconjunto. Em seguida, aplica-se "
            "<i>oversampling</i> com reposição da classe minoritária "
            "(<i>oversample_minority</i>) <b>exclusivamente sobre o conjunto de treinamento</b>, "
            "eliminando o vazamento de imagens duplicadas para validação ou teste.",
            styles["ABNTBody"],
        )
    )

    # ------------------------------------------------------------------
    # 3 ARQUITETURA DA REDE CONVOLUCIONAL E ENGENHARIA DO PROJETO
    # ------------------------------------------------------------------
    story.append(
        Paragraph(
            "3 ARQUITETURA DA REDE CONVOLUCIONAL E ENGENHARIA DO PROJETO",
            styles["ABNTHeading1"],
        )
    )
    story.append(Paragraph("3.1 Arquitetura da CNN Personalizada", styles["ABNTHeading2"]))
    story.append(
        Paragraph(
            "A arquitetura implementada em TensorFlow/Keras (<i>src/cufs_cnn/model.py</i>) "
            "equilibra capacidade de extração hierárquica de atributos e parcimônia "
            "paramétrica adequada a conjuntos de pequeno porte. Três blocos sequenciais de "
            "convolução 2D com filtros 3 × 3 e ativação ReLU (com 32, 64 e 128 mapas de "
            "características, respectivamente), intercalados por camadas de <i>MaxPooling2D</i> "
            "(2 × 2), reduzem progressivamente as dimensões espaciais enquanto ampliam a "
            "profundidade semântica.",
            styles["ABNTBody"],
        )
    )
    story.append(
        Paragraph(
            "Em vez de utilizar uma camada <i>Flatten</i> de alta dimensionalidade, optou-se "
            "por <i>GlobalAveragePooling2D</i>, que resume cada um dos 128 mapas finais pela "
            "sua média espacial e atenua drasticamente o risco de sobreajuste. O classificador "
            "final emprega uma camada densa de 64 neurônios com ativação ReLU, regularização "
            "<i>Dropout</i> com taxa de 0,5 e uma unidade de saída com ativação <b>sigmoide</b> "
            "para estimar a probabilidade contínua da classe Feminino, totalizando 101.569 "
            "parâmetros treináveis.",
            styles["ABNTBody"],
        )
    )
    story.append(
        _abnt_table(
            caption="Tabela 2 – Especificação das camadas e contagem exata de parâmetros da CNN.",
            headers=["Camada (Keras)", "Formato de Saída", "Parâmetros Treináveis"],
            rows=[
                ["Input", "(250, 200, 3)", "0"],
                ["Conv2D (32 filtros, 3 × 3, ReLU)", "(248, 198, 32)", "896"],
                ["MaxPooling2D (2 × 2)", "(124, 99, 32)", "0"],
                ["Conv2D (64 filtros, 3 × 3, ReLU)", "(122, 97, 64)", "18.496"],
                ["MaxPooling2D (2 × 2)", "(61, 48, 64)", "0"],
                ["Conv2D (128 filtros, 3 × 3, ReLU)", "(59, 46, 128)", "73.856"],
                ["MaxPooling2D (2 × 2)", "(29, 23, 128)", "0"],
                ["GlobalAveragePooling2D", "(128,)", "0"],
                ["Dense (64 unidades, ReLU)", "(64,)", "8.256"],
                ["Dropout (taxa = 0,5)", "(64,)", "0"],
                ["Dense (1 unidade, Sigmoid)", "(1,)", "65"],
                ["<b>Total de parâmetros treináveis</b>", "—", "<b>101.569</b>"],
            ],
            col_widths=[7.5 * cm, 4.5 * cm, 4.0 * cm],
            source="Fonte: Elaborada pelos autores a partir de src/cufs_cnn/model.py (2026).",
            styles=styles,
        )
    )

    story.append(
        Paragraph("3.2 Treinamento, Calibração e Protocolo de Avaliação", styles["ABNTHeading2"])
    )
    story.append(
        Paragraph(
            "O modelo é compilado com o otimizador <i>Adam</i> (taxa de aprendizado padrão de "
            "0,001) e função de perda de entropia cruzada binária (<i>binary_crossentropy</i>), "
            "sendo treinado por até 20 épocas em lotes de tamanho 32 com parada antecipada "
            "(<i>EarlyStopping</i> monitorando <i>val_loss</i>, paciência igual a 5 e "
            "restauração automática dos melhores pesos). Como extensões opcionais configuráveis "
            "via CLI ou objeto de configuração, a arquitetura suporta camadas integradas de "
            "<i>data augmentation</i> (espelhamento horizontal, rotação e <i>zoom</i> de 5%) "
            "e regularização L2 nos pesos convolucionais e densos.",
            styles["ABNTBody"],
        )
    )
    story.append(
        Paragraph(
            "Para manter a avaliação em teste livre de contaminação estatística, o limiar de "
            "decisão ótimo é determinado exclusivamente no conjunto de validação pelo índice "
            "de Youden (maximização de <i>TPR − FPR</i> sobre a curva ROC) e então aplicado às "
            "probabilidades preditas no conjunto de teste. O sistema registra ROC-AUC, "
            "acurácia, precisão, <i>recall</i>, F1-Score por classe e matriz de confusão em "
            "formato estruturado (<i>metrics.json</i>) acompanhados das respectivas figuras PNG.",
            styles["ABNTBody"],
        )
    )
    story.append(
        _abnt_table(
            caption="Tabela 3 – Hiperparâmetros padrão de treinamento e protocolo experimental.",
            headers=["Parâmetro / Componente", "Configuração Padrão", "Módulo Responsável"],
            rows=[
                ["Resolução e canais de entrada", "250 × 200 × 3 (RGB [0, 1])", "cufs_cnn.data"],
                ["Divisão estratificada", "60% treino / 20% val / 20% teste", "cufs_cnn.data"],
                ["Balanceamento", "Oversampling apenas no treino", "cufs_cnn.data"],
                [
                    "Otimizador e função de perda",
                    "Adam (lr = 1e-3) / Binary Cross-Entropy",
                    "cufs_cnn.model",
                ],
                [
                    "Épocas, lote e EarlyStopping",
                    "20 épocas / batch 32 / paciência 5",
                    "cufs_cnn.model",
                ],
                [
                    "Semente global de reprodutibilidade",
                    "seed = 23 (Python, NumPy, TF)",
                    "cufs_cnn.utils",
                ],
                [
                    "Calibração de limiar (threshold)",
                    "Índice de Youden na validação",
                    "cufs_cnn.evaluation",
                ],
            ],
            col_widths=[5.5 * cm, 6.2 * cm, 4.3 * cm],
            source="Fonte: Elaborada pelos autores a partir de src/cufs_cnn/config.py (2026).",
            styles=styles,
        )
    )

    story.append(
        Paragraph(
            "3.3 Arquitetura de Software, Execução Local e em VM",
            styles["ABNTHeading2"],
        )
    )
    story.append(
        Paragraph(
            "A base de código é organizada no pacote Python instalável <i>cufs_cnn</i> "
            "(<i>src/cufs_cnn/</i>), com separação clara entre configuração "
            "(<i>config.py</i>), ingestão e validação de dados (<i>data.py</i>), definição e "
            "treino da CNN (<i>model.py</i>), avaliação quantitativa (<i>evaluation.py</i>), "
            "visualização compatível com modo <i>headless</i> (<i>visualization.py</i>), "
            "rotulador portátil em <i>ipywidgets</i> (<i>labeling.py</i>), orquestração "
            "(<i>pipeline.py</i>) e interface de linha de comando (<i>cli.py</i>).",
            styles["ABNTBody"],
        )
    )
    story.append(
        Paragraph(
            "O projeto oferece dois modos principais de operação. No modo local, a CLI "
            "<i>cufs-cnn</i> disponibiliza os subcomandos <i>download</i>, <i>validate</i>, "
            "<i>train</i> (incluindo a opção <i>--synthetic</i> para testes rápidos sem "
            "credenciais do Kaggle), <i>evaluate</i>, <i>predict</i> e <i>notebook</i>. No "
            "modo remoto em máquina virtual, arquivos <i>Dockerfile</i>, "
            "<i>docker-compose.yml</i>, scripts de provisionamento Linux e serviço "
            "<i>systemd</i> permitem subir o JupyterLab de forma segura via túnel SSH "
            "utilizando o notebook leve <i>notebooks/cufs_cnn_vm.ipynb</i>. A qualidade "
            "contínua é verificada por <i>ruff</i> e pela suíte automatizada de testes "
            "<i>pytest</i> em integração contínua (GitHub Actions).",
            styles["ABNTBody"],
        )
    )

    # ------------------------------------------------------------------
    # 4 ANÁLISE CRÍTICA, LIMITAÇÕES E ESTRATÉGIAS DE MITIGAÇÃO
    # ------------------------------------------------------------------
    story.append(
        Paragraph(
            "4 ANÁLISE CRÍTICA, LIMITAÇÕES E ESTRATÉGIAS DE MITIGAÇÃO",
            styles["ABNTHeading1"],
        )
    )
    story.append(
        Paragraph(
            "Embora a CNN personalizada demonstre capacidade de capturar padrões faciais "
            "relevantes mesmo em treinamento do zero, o desempenho absoluto é condicionado "
            "pelas características do CUFS. Com apenas 170 amostras rotuladas após a divisão "
            "estratificada, os conjuntos de validação e teste contam com cerca de 34 imagens "
            "cada, tornando as estimativas métricas sensíveis a pequenas variações amostrais "
            "e a condições atípicas de iluminação, pose ou expressão facial.",
            styles["ABNTBody"],
        )
    )
    story.append(
        Paragraph(
            "Em termos metodológicos, o desbalanceamento original (68,2% masculino contra "
            "31,8% feminino) e os 3 desvios entre prefixo do arquivo e rótulo no CSV exigem "
            "cautela na interpretação dos erros de classificação. As salvaguardas "
            "implementadas no pipeline — separação estrita antes do <i>oversampling</i>, "
            "calibração de limiar na validação, <i>GlobalAveragePooling2D</i>, "
            "<i>Dropout(0,5)</i>, <i>EarlyStopping</i> e suporte opcional a <i>data "
            "augmentation</i> e regularização L2 — mitigam o risco de memorização do "
            "conjunto de treino e asseguram comparações experimentais confiáveis.",
            styles["ABNTBody"],
        )
    )

    # ------------------------------------------------------------------
    # 5 CONCLUSÃO E TRABALHOS FUTUROS
    # ------------------------------------------------------------------
    story.append(Paragraph("5 CONCLUSÃO E TRABALHOS FUTUROS", styles["ABNTHeading1"]))
    story.append(
        Paragraph(
            "O projeto cumpriu o objetivo de construir e documentar um fluxo completo de "
            "classificação facial binária com Redes Neurais Convolucionais no dataset CUFS, "
            "aliando experimentação em aprendizado profundo a uma base de software Python "
            "modular, testada e portável para execução local ou em máquinas virtuais. A "
            "adoção de divisão estratificada prévia ao balanceamento e calibração de limiar "
            "em validação garante rigor experimental alinhado às práticas modernas de "
            "Ciência de Dados.",
            styles["ABNTBody"],
        )
    )
    story.append(
        Paragraph(
            "Como direções de evolução futuras, destacam-se: (i) aplicação sistemática de "
            "<i>Transfer Learning</i> com arquiteturas pré-treinadas leves (como "
            "<i>MobileNetV2</i> e <i>ResNet50</i>) comparadas à CNN treinada do zero; "
            "(ii) adoção de validação cruzada estratificada em <i>k-folds</i> para reduzir "
            "a variância estatística decorrente do tamanho reduzido do CUFS; e (iii) revisão "
            "manual dos 18 arquivos ainda não rotulados e dos 3 registros com divergência "
            "nominal em <i>data/labels.csv</i>, ampliando a cobertura e a qualidade da base.",
            styles["ABNTBody"],
        )
    )

    # ------------------------------------------------------------------
    # REFERÊNCIAS (ABNT NBR 6023)
    # ------------------------------------------------------------------
    story.append(PageBreak())
    story.append(Paragraph("REFERÊNCIAS", styles["ABNTHeadingUnnumbered"]))

    references = [
        (
            "ABADI, M. et al. <b>TensorFlow</b>: Large-Scale Machine Learning on Heterogeneous "
            "Systems. 2015. Disponível em: https://www.tensorflow.org/. Acesso em: 02 dez. 2026."
        ),
        (
            "CHOLLET, F. <b>Deep Learning with Python</b>. Shelter Island: Manning "
            "Publications, 2018."
        ),
        (
            "GOODFELLOW, I.; BENGIO, Y.; COURVILLE, A. <b>Deep Learning</b>. Cambridge: MIT "
            "Press, 2016."
        ),
        (
            "KHAN, A. <b>CUHK Face Sketch Database (CUFS)</b>. Kaggle, 2020. Disponível em: "
            "https://www.kaggle.com/datasets/arbazkhan971/cuhk-face-sketch-database-cufs. "
            "Acesso em: 02 dez. 2026."
        ),
        (
            "PEDREGOSA, F. et al. Scikit-learn: Machine Learning in Python. <b>Journal of "
            "Machine Learning Research</b>, v. 12, p. 2825–2830, 2011."
        ),
        (
            "WANG, X.; TANG, X. Face Photo-Sketch Synthesis and Recognition. <b>IEEE "
            "Transactions on Pattern Analysis and Machine Intelligence</b>, v. 31, n. 11, "
            "p. 1955–1967, 2009."
        ),
    ]
    for ref in references:
        story.append(Paragraph(ref, styles["ABNTReference"]))

    return story


def generate_report(output_path: Path) -> Path:
    """Gera o PDF ABNT completo em ``output_path`` usando duas passagens para o Sumário."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    styles = _build_styles()
    doc = ABNTReportTemplate(
        str(target),
        pagesize=A4,
        title=(
            "Classificação Binária de Imagens Faciais com Redes Neurais Convolucionais "
            "no Dataset CUHK Face Sketch Database (CUFS)"
        ),
        author="Maick Vieira Alves; Willian Rullian Ferreira dos Anjos",
        subject="Relatório Técnico ABNT - Residência de Software TIC 36 (RESTIC36)",
    )
    story = _build_story(styles)
    doc.multiBuild(story)
    return target


def main() -> int:
    """Ponto de entrada CLI para geração do relatório técnico ABNT."""
    parser = argparse.ArgumentParser(
        description="Gera o relatório técnico ABNT em PDF para o projeto CUFS CNN."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/Relatorio_Tecnico_ABNT_Detalhado.pdf"),
        help="Caminho de saída do arquivo PDF.",
    )
    args = parser.parse_args()
    out = generate_report(args.output)
    print(f"Relatório técnico ABNT gerado com sucesso em: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
