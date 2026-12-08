"""Return stored medicine facts without allowing generated doses or indications."""

from Service.common.medicine_catalog import NO_MATCH, NOTHING_DETECTED, load_medicines


class MedicineModelChinese:
    def __init__(self):
        self.medicine_info = self.load_medicine_context()

    def load_medicine_context(self):
        return load_medicines()

    def inquire_medicine(self, medicine_name):
        return next(
            (medicine for medicine in self.medicine_info
             if medicine["药品名称"] == medicine_name),
            None,
        )

    def invoke(self, medicine_name):
        context = self.inquire_medicine(medicine_name)
        if not context or medicine_name in {NO_MATCH, NOTHING_DETECTED}:
            return "未找到可核实的药品信息，请核对包装并咨询药师。"
        facts = [f"药品名称：{context['药品名称']}。"]
        # Keep the source wording and warnings. No generative compression of doses.
        for field, value in context.items():
            if field != "药品名称" and value and value != "null":
                facts.append(f"{field}：{value}。")
        return "".join(facts)
