# bmi_server.py — MCP服务器，提供BMI计算工具
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("BMI Calculator")


@mcp.tool()
def calculate_bmi(weight: float, height: float) -> dict:
    """
    计算BMI指数
    
    参数:
        weight: 体重，单位公斤
        height: 身高，单位米
    
    返回:
        包含BMI值和健康分类的字典
    """
    bmi = weight / (height ** 2)
    
    if bmi < 18.5:
        category = "偏瘦"
    elif bmi < 24:
        category = "正常范围"
    elif bmi < 28:
        category = "偏胖"
    else:
        category = "肥胖"
    
    return {
        "bmi": round(bmi, 2),
        "category": category,
        "weight": weight,
        "height": height
    }


if __name__ == "__main__":
    # 使用Streamable HTTP传输方式
    mcp.run(transport="streamable-http")
