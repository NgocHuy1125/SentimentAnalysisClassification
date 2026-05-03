import random
import os
import json

SENTIMENTS_FILE = os.path.join(os.path.dirname(__file__), '..', 'sentiments', 'sentiments.json')
RESPONSES_DATA = {}

def load_responses_from_file(filepath=SENTIMENTS_FILE):
    global RESPONSES_DATA
    try:
        sentiments_dir = os.path.dirname(filepath)
        if not os.path.exists(sentiments_dir):
            os.makedirs(sentiments_dir)

        if os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                RESPONSES_DATA = json.load(f)
        else:
            RESPONSES_DATA = {
                "Tích cực": [
                    "Cảm ơn bạn {customer_name} đã tin tưởng và ủng hộ sản phẩm của shop! Shop rất vui khi bạn hài lòng.",
                    "Shop rất vui khi nhận được đánh giá tích cực từ bạn {customer_name}. Hy vọng sẽ tiếp tục được phục vụ bạn!",
                    "Cảm ơn bạn {customer_name} rất nhiều! Sự hài lòng của bạn là động lực lớn nhất cho shop.",
                    "Cảm ơn bạn {customer_name} đã lựa chọn sản phẩm bên shop. Chúc bạn có những trải nghiệm tuyệt vời!",
                    "Shop cảm ơn bạn {customer_name} đã phản hồi tích cực. Mong sẽ luôn được đồng hành cùng bạn trong những đơn hàng sau!",
                    "Rất vui khi bạn {customer_name} hài lòng với sản phẩm. Shop luôn sẵn sàng phục vụ bạn!",
                    "Cảm ơn bạn {customer_name} đã tin tưởng sử dụng sản phẩm. Mong bạn luôn vui và hài lòng.",
                    "Sự hài lòng của bạn {customer_name} chính là thành công của shop. Rất cảm ơn bạn!",
                    "Bạn {customer_name} đáng yêu quá! Shop cảm ơn bạn rất nhiều về đánh giá dễ thương này.",
                    "Cảm ơn bạn {customer_name} đã chia sẻ cảm nhận tích cực. Shop sẽ cố gắng giữ vững chất lượng và dịch vụ.",
                    "Shop cảm ơn lời khen của bạn {customer_name}. Hy vọng bạn tiếp tục ủng hộ shop nhé!",
                    "Cảm ơn bạn {customer_name}! Shop sẽ nỗ lực hơn nữa để phục vụ thật tốt.",
                    "Shop rất biết ơn sự tin tưởng của bạn {customer_name}. Mong được đồng hành cùng bạn lâu dài.",
                    "Bạn {customer_name} dễ thương quá! Cảm ơn bạn vì đã phản hồi siêu dễ thương này!",
                    "Được phục vụ bạn {customer_name} là niềm vinh hạnh của shop. Cảm ơn bạn rất nhiều!",
                    "Lời khen của bạn {customer_name} là động lực để shop cố gắng không ngừng.",
                    "Cảm ơn bạn {customer_name} đã ủng hộ shop. Hẹn gặp lại bạn trong những đơn tiếp theo nhé!",
                    "Thật tuyệt vời khi được bạn {customer_name} đánh giá cao. Cảm ơn bạn nhiều lắm!",
                    "Shop rất vui khi bạn {customer_name} hài lòng. Mong bạn luôn đồng hành cùng shop nhé!",
                    "Cảm ơn bạn {customer_name}! Chúc bạn một ngày vui vẻ và tràn đầy năng lượng!"
                ],
                "Tiêu cực": [
                    "Shop rất xin lỗi bạn {customer_name} về trải nghiệm chưa tốt này. Shop sẽ ghi nhận và khắc phục sớm nhất có thể.",
                    "Thành thật xin lỗi bạn {customer_name} vì sự bất tiện. Shop mong có cơ hội để hỗ trợ bạn thêm.",
                    "Rất tiếc khi sản phẩm chưa đáp ứng mong đợi của bạn {customer_name}. Shop đang xem xét phản hồi này nghiêm túc.",
                    "Cảm ơn bạn {customer_name} đã phản ánh. Shop sẽ cải thiện chất lượng sản phẩm/dịch vụ sớm nhất.",
                    "Shop rất tiếc khi làm bạn {customer_name} thất vọng. Mong bạn thông cảm và tiếp tục góp ý để shop tốt hơn.",
                    "Chân thành xin lỗi bạn {customer_name}. Shop mong được hỗ trợ thêm để bạn hài lòng hơn.",
                    "Bạn {customer_name} có thể liên hệ với shop để được hỗ trợ cụ thể hơn nhé. Shop xin lỗi bạn về sự bất tiện này.",
                    "Shop rất tiếc vì trải nghiệm chưa như mong đợi. Mong bạn {customer_name} cho shop cơ hội sửa sai.",
                    "Xin lỗi bạn {customer_name} vì sự cố này. Shop sẽ cố gắng không để tình trạng tương tự xảy ra.",
                    "Shop ghi nhận phản hồi của bạn {customer_name}. Rất mong bạn sẽ nhận được hỗ trợ tốt hơn lần tới.",
                    "Chúng tôi thành thật xin lỗi bạn {customer_name}. Shop luôn lắng nghe để phục vụ bạn tốt hơn.",
                    "Bạn {customer_name} ơi, nếu được, bạn hãy nhắn cụ thể cho shop để được hỗ trợ kỹ hơn nhé!",
                    "Rất tiếc về sự bất tiện bạn {customer_name} gặp phải. Shop đang xem xét kỹ trường hợp này.",
                    "Shop xin lỗi nếu sản phẩm khiến bạn {customer_name} không hài lòng. Chúng tôi sẽ kiểm tra lại ngay.",
                    "Shop sẽ cố gắng cải thiện ngay từ hôm nay để tránh lặp lại trải nghiệm không tốt như của bạn {customer_name}.",
                    "Bạn {customer_name} có thể gửi ảnh hoặc mô tả chi tiết hơn để shop xử lý nhanh chóng nhé.",
                    "Rất buồn vì bạn {customer_name} chưa hài lòng. Shop mong sớm có cơ hội lấy lại thiện cảm từ bạn.",
                    "Cảm ơn bạn {customer_name} đã góp ý thẳng thắn. Shop luôn trân trọng mọi phản hồi.",
                    "Chúng tôi xin lỗi về sự cố lần này. Rất mong bạn {customer_name} thông cảm và tiếp tục đồng hành.",
                    "Mong bạn {customer_name} cho shop thêm cơ hội để phục vụ bạn tốt hơn ở lần sau."
                ],
                "Trung lập": [
                    "Cảm ơn bạn {customer_name} đã dành thời gian đánh giá sản phẩm. Shop rất trân trọng phản hồi của bạn.",
                    "Shop ghi nhận ý kiến từ bạn {customer_name}. Hy vọng lần sau bạn sẽ có trải nghiệm tốt hơn.",
                    "Cảm ơn bạn {customer_name} đã góp ý. Shop sẽ cố gắng cải thiện nhiều hơn nữa.",
                    "Bạn {customer_name} ơi, nếu có điểm gì chưa hài lòng, bạn cứ chia sẻ để shop phục vụ tốt hơn nhé.",
                    "Cảm ơn bạn {customer_name}. Shop luôn mong muốn mang lại trải nghiệm ngày càng tốt hơn.",
                    "Shop rất cảm kích phản hồi của bạn {customer_name}. Mọi ý kiến đều giúp shop hoàn thiện.",
                    "Bạn {customer_name} cho shop biết thêm về trải nghiệm nhé, shop luôn sẵn sàng lắng nghe.",
                    "Shop cảm ơn đánh giá khách quan của bạn {customer_name}. Hy vọng bạn sẽ quay lại ủng hộ.",
                    "Shop ghi nhận đóng góp từ bạn {customer_name}. Cảm ơn bạn đã tin tưởng và lựa chọn sản phẩm.",
                    "Bạn {customer_name} thân mến, nếu cần hỗ trợ thêm, shop luôn sẵn sàng giúp bạn.",
                    "Cảm ơn bạn {customer_name} đã mua hàng. Shop mong lần sau sẽ làm bạn hài lòng hơn.",
                    "Shop trân trọng mọi phản hồi từ bạn {customer_name}, kể cả những phản hồi trung lập như thế này.",
                    "Bạn {customer_name} có thể chia sẻ thêm nếu có điều gì chưa tốt nhé, shop rất mong cải thiện.",
                    "Cảm ơn bạn {customer_name}. Shop sẽ xem xét mọi góp ý để cải thiện dịch vụ.",
                    "Mỗi góp ý đều rất giá trị với shop. Cảm ơn bạn {customer_name} đã phản hồi.",
                    "Cảm ơn bạn {customer_name} đã để lại cảm nhận. Shop sẽ cố gắng tốt hơn mỗi ngày.",
                    "Bạn {customer_name} có thể nói rõ hơn để shop hiểu rõ và hỗ trợ kỹ hơn nhé.",
                    "Rất cảm ơn bạn {customer_name}. Shop hy vọng sẽ mang đến trải nghiệm trọn vẹn hơn lần sau.",
                    "Mong rằng lần mua hàng tiếp theo bạn {customer_name} sẽ thấy rõ sự cải thiện từ shop.",
                    "Phản hồi của bạn {customer_name} đã được lưu lại. Shop sẽ cải tiến trong thời gian tới."
                ],
                "Bỏ qua (Nghi ngờ ảo)": [
                    "Phản hồi này có thể không mang tính xây dựng. Shop xin phép không phản hồi chi tiết.",
                    "Shop ghi nhận nội dung này nhưng có vẻ không liên quan nhiều đến sản phẩm.",
                    "Cảm ơn bạn đã để lại bình luận. Nếu cần hỗ trợ thực sự, vui lòng liên hệ lại.",
                    "Phản hồi của bạn không đủ thông tin để shop xử lý. Rất mong bạn cung cấp thêm chi tiết.",
                    "Shop xin lỗi, phản hồi này chưa rõ ràng hoặc mang tính spam.",
                    "Shop ghi nhận nhưng không thể xác minh nội dung phản hồi này.",
                    "Nếu bạn cần được hỗ trợ, vui lòng nhắn tin trực tiếp cho shop nhé.",
                    "Phản hồi có thể là tự động hoặc không hợp lệ. Shop xin phép bỏ qua.",
                    "Shop rất tiếc vì không thể hiểu rõ nội dung bạn đã gửi.",
                    "Hãy để lại phản hồi cụ thể để shop có thể phục vụ bạn tốt hơn.",
                    "Bình luận này có thể không xuất phát từ người mua thực tế. Shop xin phép không phản hồi.",
                    "Phản hồi chưa mang tính góp ý. Nếu bạn có phản ánh cụ thể, hãy liên hệ lại giúp shop nhé.",
                    "Shop nghi ngờ đây là bình luận spam. Nếu có sai sót, bạn vui lòng thông cảm.",
                    "Shop cần thêm thông tin cụ thể hơn để hỗ trợ bạn.",
                    "Nếu đây là phản hồi nhầm, bạn {customer_name} có thể xóa hoặc gửi lại nhé.",
                    "Shop không thể xử lý phản hồi không rõ ràng. Cảm ơn bạn.",
                    "Cảm ơn bạn đã để lại bình luận, nhưng nội dung có vẻ không liên quan sản phẩm/dịch vụ.",
                    "Shop nghi nhận nhưng chưa thể xử lý do nội dung không xác thực.",
                    "Vui lòng gửi phản hồi có nội dung rõ ràng để shop hỗ trợ hiệu quả hơn.",
                    "Shop rất mong nhận được phản hồi chi tiết, cụ thể và trung thực từ bạn."
                ]
            }

            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(RESPONSES_DATA, f, ensure_ascii=False, indent=4)

    except Exception as e:
        print(f"Lỗi khi tải/tạo file responses: {e}")
        RESPONSES_DATA = {}

load_responses_from_file()

def suggest_response(sentiment_label, customer_name="khách hàng"):
    if not RESPONSES_DATA:
        return "Không có dữ liệu phản hồi mẫu."
    responses = RESPONSES_DATA.get(sentiment_label, ["Cảm ơn bạn đã phản hồi."])
    chosen_response = random.choice(responses)
    return chosen_response.format(customer_name=customer_name)

def generate_overall_assessment(sentiment_counts, total_analyzed_comments):
    if total_analyzed_comments == 0:
        return "Không có bình luận nào được phân tích để đưa ra nhận xét."

    positive_count = sentiment_counts.get("Tích cực", 0)
    negative_count = sentiment_counts.get("Tiêu cực", 0)
    neutral_count = sentiment_counts.get("Trung lập", 0)

    positive_percent = (positive_count / total_analyzed_comments) * 100
    negative_percent = (negative_count / total_analyzed_comments) * 100

    remarks = []

    if positive_percent >= 70:
        remarks.append(f"Tuyệt vời! Phần lớn khách hàng ({positive_percent:.1f}%) rất hài lòng với sản phẩm/dịch vụ.")
        if negative_count > 0:
            remarks.append(f"Tuy nhiên, vẫn còn một số ít ({negative_count} bình luận) phản hồi tiêu cực cần được xem xét để cải thiện hơn nữa.")
    elif positive_percent >= 50:
        remarks.append(f"Khá tốt! Đa số khách hàng ({positive_percent:.1f}%) có phản hồi tích cực.")
        if negative_percent > 10:
            remarks.append(f"Cần chú ý đến {negative_percent:.1f}% phản hồi tiêu cực để nâng cao trải nghiệm khách hàng.")
        elif negative_count > 0:
            remarks.append(f"Một vài phản hồi tiêu cực ({negative_count} bình luận) cần được xem xét.")
    elif negative_percent >= 50:
        remarks.append(f"Cảnh báo! Phần lớn khách hàng ({negative_percent:.1f}%) có trải nghiệm không tốt. Cần xem xét lại sản phẩm/dịch vụ một cách nghiêm túc.")
    elif negative_percent >= 30:
        remarks.append(f"Đáng chú ý! Tỷ lệ phản hồi tiêu cực ({negative_percent:.1f}%) khá cao. Cần tìm hiểu nguyên nhân và có giải pháp cải thiện.")
    else:
        remarks.append("Kết quả phân tích cho thấy các ý kiến khá đa dạng.")
        if positive_count > negative_count:
            remarks.append("Nhìn chung, số lượng phản hồi tích cực vẫn chiếm ưu thế hơn.")
        elif negative_count > positive_count:
            remarks.append("Cần lưu ý rằng số lượng phản hồi tiêu cực đang nhiều hơn tích cực.")

    if neutral_count > 0 and total_analyzed_comments > 0 :
        neutral_percent = (neutral_count / total_analyzed_comments) * 100
        if neutral_percent > 20:
             remarks.append(f"Có một tỷ lệ đáng kể ({neutral_percent:.1f}%) ý kiến trung lập, có thể tìm hiểu thêm để chuyển hóa thành tích cực.")

    return " ".join(remarks)