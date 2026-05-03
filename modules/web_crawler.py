import streamlit as st
import undetected_chromedriver as uc
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import time
import random
import traceback

def crawl_lazada_comments_selenium(product_url, max_pages=5, scroll_pauses=10):
    comments_data = []
    product_name = "Sản phẩm Lazada"
    page_progress = st.empty()

    options = uc.ChromeOptions()
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-gpu")
    options.add_argument("--window-size=1280,720")
    options.add_argument("--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/110.0.0.0 Safari/537.36")

    driver = None
    try:
        with st.spinner(f"Đang khởi tạo trình duyệt và truy cập URL..."):
            driver = uc.Chrome(options=options)
            driver.implicitly_wait(5)
            driver.get(product_url)
            time.sleep(random.uniform(5,8))

        # Lấy tên sản phẩm
        try:
            possible_title_selectors = [
                "h1.pdp-mod-product-badge-title",
                ".pdp-mod-product-badge-title",
                "//h1[contains(@class, 'pdp-mod-product-badge-title')]"
            ]
            for selector in possible_title_selectors:
                try:
                    title_element = driver.find_element(By.CSS_SELECTOR if not selector.startswith("//") else By.XPATH, selector)
                    if title_element and title_element.text.strip():
                        product_name = title_element.text.strip()
                        st.info(f"Đã lấy tên sản phẩm: {product_name}")
                        break
                except:
                    continue
            if product_name == "Sản phẩm Lazada":
                 st.warning("Không lấy được tên sản phẩm tự động, sử dụng tên mặc định.")
        except Exception as e:
            st.warning(f"Lỗi khi lấy tên sản phẩm: {e}. Sử dụng tên mặc định.")

        with st.spinner(f"Đang cuộn trang để tải bình luận..."):
            try:
                review_section_anchor = driver.find_element(By.ID, "module_product_review")
                driver.execute_script("arguments[0].scrollIntoView({behavior: 'smooth', block: 'center'});", review_section_anchor)
                st.info("Đã cuộn đến khu vực đánh giá.")
                time.sleep(2)
            except:
                st.warning("Không tìm thấy ID 'module_product_review', sẽ cuộn toàn trang.")

            last_height = driver.execute_script("return document.body.scrollHeight")
            for i in range(scroll_pauses):
                driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
                time.sleep(random.uniform(2.5, 4))

                if i % 3 == 0 and i > 0:
                    try:
                        view_more_button = driver.find_element(By.XPATH, "//button[contains(., 'Xem thêm') and contains(@class, 'review-view-more')]")
                        if view_more_button.is_displayed() and view_more_button.is_enabled():
                            driver.execute_script("arguments[0].click();", view_more_button)
                            st.info(f"Đã nhấn nút 'Xem thêm' bình luận (lần {i+1}).")
                            time.sleep(random.uniform(3,5))
                    except:
                        pass

                new_height = driver.execute_script("return document.body.scrollHeight")
                if new_height == last_height and i > scroll_pauses // 2 :
                    st.info(f"Chiều cao trang không đổi sau khi cuộn lần {i+1}, có thể đã hết nội dung.")
                    break
                last_height = new_height
                page_progress.info(f"Đã cuộn lần {i+1}/{scroll_pauses}...")
        
        st.info("Hoàn tất cuộn trang. Bắt đầu lấy bình luận.")
        time.sleep(3)

        current_page_attempt = 0
        collected_comments_hashes = set()

        while current_page_attempt < max_pages * 2 :
            page_progress.info(f"Đang xử lý trang/lần thử {current_page_attempt + 1}...")
            time.sleep(random.uniform(3, 5))
            
            review_block_selector = "div.item"
            
            try:
                review_blocks = driver.find_elements(By.CSS_SELECTOR, review_block_selector)
                if not review_blocks:
                    review_blocks = driver.find_elements(By.XPATH, "//div[contains(@class, 'item') and .//span[contains(@class, 'reviewer')]]")
                st.info(f"Tìm thấy {len(review_blocks)} khối bình luận trên trang hiện tại.")
            except Exception as e:
                st.error(f"Lỗi khi tìm các khối bình luận: {e}")
                break

            if not review_blocks and current_page_attempt > 0:
                st.info(f"Không tìm thấy thêm khối bình luận.")
                break
            
            new_comments_on_this_pass = 0
            for block_idx, block in enumerate(review_blocks):
                try:
                    try:
                        name_el = block.find_element(By.CSS_SELECTOR, "span.reviewer")
                        name = name_el.text.strip() if name_el.text.strip() else "Ẩn danh"
                    except:
                        name = "Ẩn danh"
                    
                    try:
                        content_el = block.find_element(By.CSS_SELECTOR, ".item-content-main-content-reviews-item span")
                        content = content_el.text.strip()
                    except:
                        content = ""

                    rating = 0
                    try:
                        star_elements = block.find_elements(By.CSS_SELECTOR, ".container-star.review-star img.star")
                        rating = len(star_elements)
                    except:
                        pass

                    try:
                        time_el = block.find_element(By.CSS_SELECTOR, "span.time")
                        comment_time = time_el.text.strip()
                    except:
                        comment_time = ""

                    if content:
                        comment_hash = hash(name + content[:50])
                        if comment_hash not in collected_comments_hashes:
                            comments_data.append({
                                "Ten_Khach_Hang": name,
                                "Binh_Luan": content,
                                "Rating": rating,
                                "Thoi_Gian_Dang": comment_time,
                                "Ten_San_Pham": product_name
                            })
                            collected_comments_hashes.add(comment_hash)
                            new_comments_on_this_pass +=1
                except Exception as e_block:
                    st.warning(f"Lỗi khi xử lý 1 khối bình luận (khối {block_idx+1}): {e_block}")
                    continue
            
            st.info(f"Lần thử {current_page_attempt + 1}: Thêm được {new_comments_on_this_pass} bình luận mới. Tổng: {len(comments_data)}")

            if len(comments_data) >= max_pages * 5 and new_comments_on_this_pass == 0 :
                 st.info("Đã lấy đủ số lượng bình luận mong muốn hoặc không có bình luận mới trên các trang đã qua.")
                 break
            if current_page_attempt >= max_pages * 2:
                 st.warning("Đã đạt số lần thử tối đa để chuyển trang.")
                 break

            try:
                with st.spinner(f"Tìm nút 'Trang tiếp theo'..."):
                    next_btn_xpath = "//button[contains(@class, 'next-pagination-item') and contains(@class, 'next') and not(contains(@class, 'next-disabled')) and not(@disabled)]"
                    next_btn_css = "button.next-pagination-item.next:not(.next-disabled):not([disabled])"
                    next_btn = None
                    try:
                        next_btn = WebDriverWait(driver, 5).until(
                            EC.element_to_be_clickable((By.XPATH, next_btn_xpath))
                        )
                        st.info("Tìm thấy nút 'Next' bằng XPATH và có thể click.")
                    except:
                        try:
                            next_btn = WebDriverWait(driver, 5).until(
                                EC.element_to_be_clickable((By.CSS_SELECTOR, next_btn_css))
                            )
                            st.info("Tìm thấy nút 'Next' bằng CSS và có thể click.")
                        except:
                            st.info("Không tìm thấy nút 'Trang tiếp theo' hoặc đã ở trang cuối.")
                            break

                    if next_btn:
                        driver.execute_script("arguments[0].scrollIntoView({behavior: 'smooth', block: 'center'});", next_btn)
                        time.sleep(1)
                        driver.execute_script("arguments[0].click();", next_btn)
                        st.success(f"Đã chuyển sang trang tiếp theo (lần thử {current_page_attempt + 1}).")
                        time.sleep(random.uniform(4, 6))
                    else:
                        st.info("Không tìm thấy nút 'Trang tiếp theo' (WebDriverWait) hoặc đã ở trang cuối.")
                        break
            except Exception as e_next:
                st.warning(f"Lỗi khi tìm hoặc nhấn nút 'Trang tiếp theo': {e_next}. Dừng lấy bình luận.")
                break
            
            current_page_attempt += 1
            page_progress.empty()

        st.success(f"Hoàn tất cào dữ liệu. Tổng cộng {len(comments_data)} bình luận.")

    except Exception as e:
        st.error(f"Lỗi nghiêm trọng trong quá trình cào dữ liệu: {e}")
        st.error(traceback.format_exc())
    finally:
        if driver:
            driver.quit()
        page_progress.empty()
    return comments_data, product_name