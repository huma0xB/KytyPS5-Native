#ifndef EMULATOR_SRC_GRAPHICS_PRESENTATION_MENUSHM_H_
#define EMULATOR_SRC_GRAPHICS_PRESENTATION_MENUSHM_H_

// The picture of a game menu that draws into a shared memory file (Vice Suite / Flamant, "VSOVRLY1"), put into the
// presented image with Kyty's own overlays. The menu's window (vs-overlay) did this from outside: the compositor then
// had to draw every frame again, behind the game's work on the GPU, instead of handing Kyty's image to the screen.
// KYTY_MENU_OVERLAY=1 switches it on. A thread reads and scales the tiles; the present thread never waits for it, and
// the pixels go up in the present's own command buffer. Included by systemOverlay.cpp only.

#include "common/liveFlags.h"
#include "graphics/host_gpu/graphicContext.h"
#include "imgui.h"
#include "imgui_impl_vulkan.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <pthread.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace Libs::Graphics {

struct MenuRect {
	uint32_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;
	[[nodiscard]] bool Empty() const { return x1 <= x0 || y1 <= y0; }
};

class MenuShmReader {
public:
	static constexpr uint32_t kElems = 4;

	static MenuShmReader& Get() {
		static auto* reader = new MenuShmReader; // lives as long as the process: its thread reads it to the end
		return *reader;
	}
	[[nodiscard]] static bool Wanted() {
		static const bool configured = std::getenv("KYTY_MENU_OVERLAY") != nullptr;
		static const Common::Live::Int on("KYTY_MENU_OVERLAY", 0);
		return configured && on.Get() == 1;
	}
	[[nodiscard]] bool Visible() const { return m_live.load(std::memory_order_acquire) != 0 && Wanted(); }

	void Start() {
		std::call_once(m_once, [this] { std::thread([this] { Run(); }).detach(); });
	}

	// Present thread. The worker holds the lock while it scales: the picture then simply comes one frame later.
	std::mutex             mutex;
	uint32_t               width = 0, height = 0, live = 0;
	std::vector<uint32_t>  pixels; // RGBA, straight alpha
	std::vector<MenuRect>  dirty;
	std::array<MenuRect, kElems> elems {};

	void SetExtent(uint32_t w, uint32_t h) { m_wanted.store((static_cast<uint64_t>(w) << 32u) | h, std::memory_order_release); }

private:
	static constexpr uint32_t kW = 3840, kH = 2160, kTile = 0x10000, kTilesX = 30, kTilesY = 17;
	static constexpr size_t   kHeader = 0x4000, kBytes = 0x1FE0000;
	static_assert(kBytes / kTile == kTilesX * kTilesY);

	struct Header {
		uint64_t magic;
		uint32_t version, seq, live, width, height, offset;
		struct { uint32_t x, y, w, h; } rect[kElems];
		uint64_t beat_ms;
	};
	struct Taps { uint16_t n = 0, src[5] {}, w[5] {}; };

	static uint32_t Load(const uint32_t& v) { return __atomic_load_n(&v, __ATOMIC_ACQUIRE); }

	static std::vector<Taps> MakeTaps(uint32_t out, uint32_t src) {
		std::vector<Taps> t(out);
		for (uint32_t o = 0; o < out; o++) {
			const uint64_t a = uint64_t(o) * src * 1024u / out, b = std::max<uint64_t>(uint64_t(o + 1) * src * 1024u / out, a + 1);
			uint32_t       sum = 0;
			auto&          v   = t[o];
			for (uint32_t s = uint32_t(a >> 10u); s < src && (uint64_t(s) << 10u) < b && v.n < 5; s++) {
				const uint64_t lo = std::max<uint64_t>(uint64_t(s) << 10u, a), hi = std::min<uint64_t>((uint64_t(s) + 1u) << 10u, b);
				const auto     w  = uint32_t((hi - lo) * 256u / (b - a));
				v.src[v.n] = uint16_t(s);
				v.w[v.n++] = uint16_t(w);
				sum += w;
			}
			v.w[0] = uint16_t(v.w[0] + 256u - sum);
		}
		return t;
	}

	void Run() {
		pthread_setname_np(pthread_self(), "kyty-menu");
		for (uint32_t x = 0; x < kW; x++) {
			m_xo[x] = ((x >> 7u) << 16u) | ((x & 3u) << 2u) | (((x >> 2u) & 1u) << 7u) | (((x >> 3u) & 1u) << 8u) | (((x >> 4u) & 1u) << 9u) |
			          (((x >> 6u) & 1u) << 10u) | (((x >> 5u) & 1u) << 11u) | (((x >> 4u) & 1u) << 13u) | (((x >> 6u) & 1u) << 15u);
		}
		for (uint32_t y = 0; y < kH; y++) {
			m_yb[y] = ((y >> 7u) * kTilesX) << 16u;
			m_yo[y] = ((y & 7u) << 4u) | (((y >> 3u) & 1u) << 8u) | (((y >> 4u) & 1u) << 9u) | (((y >> 5u) & 1u) << 10u) |
			          (((y >> 6u) & 1u) << 11u) | (((y >> 3u) & 1u) << 12u) | (((y >> 6u) & 1u) << 14u);
		}
		const char*       env  = std::getenv("VICE_SUITE_SHM");
		const std::string path = env != nullptr && env[0] != 0 ? env : "/dev/shm/vice-suite-overlay-" + std::to_string(getuid());
		while (true) {
			if (const auto* file = Open(path); file != nullptr) {
				std::fprintf(stderr, "menu overlay: drawing %s into the presented image\n", path.c_str());
				Follow(file, path);
				m_live.store(0, std::memory_order_release);
				munmap(const_cast<uint8_t*>(file), kHeader + kBytes);
			}
			std::this_thread::sleep_for(std::chrono::seconds(1));
		}
	}

	// Only a file whose clock moves is mapped: one left by an earlier game must not show its last picture.
	const uint8_t* Open(const std::string& path) {
		const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
		if (fd < 0) {
			return nullptr;
		}
		struct stat st {};
		Header      a {}, b {};
		void*       map = MAP_FAILED;
		if (fstat(fd, &st) == 0 && st.st_size >= off_t(kHeader + kBytes) && pread(fd, &a, sizeof(a), 0) == ssize_t(sizeof(a)) &&
		    a.magic == 0x31594C52564F5356ull && a.width == kW && a.height == kH && a.offset == kHeader) {
			std::this_thread::sleep_for(std::chrono::milliseconds(500));
			if (pread(fd, &b, sizeof(b), 0) == ssize_t(sizeof(b)) && b.beat_ms != a.beat_ms) {
				map     = mmap(nullptr, kHeader + kBytes, PROT_READ, MAP_SHARED, fd, 0);
				m_inode = st.st_ino;
			}
		}
		close(fd);
		return map == MAP_FAILED ? nullptr : static_cast<const uint8_t*>(map);
	}

	void Follow(const uint8_t* file, const std::string& path) {
		using Clock      = std::chrono::steady_clock;
		const auto& h    = *reinterpret_cast<const Header*>(file);
		const auto* fb   = file + kHeader;
		auto*       snap = static_cast<uint8_t*>(mmap(nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
		if (snap == MAP_FAILED) {
			return;
		}
		uint64_t          extent = 0, beat = 0;
		uint32_t          seen = ~Load(h.seq), shown = 0, retries = 0;
		auto              beat_at = Clock::now(), busy_at = Clock::time_point {}, checked = beat_at;
		std::vector<bool> changed(size_t(kTilesX) * kTilesY);
		const bool        bracketed = h.version >= 2;
		while (true) {
			const auto now = Clock::now();
			if (const auto b = __atomic_load_n(&h.beat_ms, __ATOMIC_ACQUIRE); b != beat) {
				beat    = b;
				beat_at = now;
			}
			const bool alive = now - beat_at < std::chrono::seconds(3);
			if (!alive && now - checked > std::chrono::seconds(2)) {
				checked = now;
				struct stat st {};
				if (stat(path.c_str(), &st) != 0 || st.st_ino != m_inode) {
					break; // another game's file, or none
				}
			}
			const auto wanted = m_wanted.load(std::memory_order_acquire);
			const auto seq    = Load(h.seq);
			const auto live_n = alive ? Load(h.live) & ((1u << kElems) - 1u) : 0u;
			if (!Wanted() || wanted == 0) {
				std::this_thread::sleep_for(std::chrono::milliseconds(25));
				m_live.store(live_n, std::memory_order_release); // so that a first present is asked for its extent
				continue;
			}
			if (seq == seen && live_n == shown && wanted == extent) {
				std::this_thread::sleep_for(std::chrono::milliseconds(shown != 0 ? 4 : 25));
				continue;
			}
			if (live_n != 0) {
				if (bracketed && (seq & 1u) != 0) {
					if (busy_at == Clock::time_point {}) {
						busy_at = now;
					}
					if (now - busy_at < std::chrono::milliseconds(250)) {
						std::this_thread::sleep_for(std::chrono::microseconds(300));
						continue;
					}
				}
				busy_at = {};
				for (uint32_t e = 0; e < kElems; e++) {
					if ((live_n >> e & 1u) == 0) {
						continue;
					}
					const auto&    r  = h.rect[e];
					const uint32_t x0 = std::min(r.x, kW), y0 = std::min(r.y, kH), x1 = uint32_t(std::min<uint64_t>(uint64_t(r.x) + r.w + 4u, kW)),
					               y1 = uint32_t(std::min<uint64_t>(uint64_t(r.y) + r.h + 4u, kH));
					for (uint32_t ty = y0 >> 7u; ty < (y1 + 127u) >> 7u; ty++) {
						for (uint32_t tx = x0 >> 7u; tx < (x1 + 127u) >> 7u; tx++) {
							const size_t i = size_t(ty) * kTilesX + tx;
							if (std::memcmp(snap + i * kTile, fb + i * kTile, kTile) != 0) {
								std::memcpy(snap + i * kTile, fb + i * kTile, kTile);
								changed[i] = true;
							}
						}
					}
				}
				if (bracketed && Load(h.seq) != seq && ++retries < 200) {
					std::this_thread::sleep_for(std::chrono::microseconds(300));
					continue;
				}
				retries = 0;
			}
			{
				std::scoped_lock lock(mutex);
				if (wanted != extent) {
					extent = wanted;
					width  = uint32_t(wanted >> 32u);
					height = uint32_t(wanted);
					pixels.assign(size_t(width) * height, 0u);
					dirty.clear();
					m_tx = MakeTaps(width, kW);
					m_ty = MakeTaps(height, kH);
					for (size_t i = 0; i < changed.size(); i++) {
						changed[i] = true; // whatever was copied so far, at the new size
					}
				}
				for (uint32_t e = 0; e < kElems; e++) {
					const auto& r = h.rect[e];
					elems[e]      = Out(r.x, r.y, uint64_t(r.x) + r.w, uint64_t(r.y) + r.h, 0);
				}
				for (uint32_t ty = 0; ty < kTilesY; ty++) {
					for (uint32_t tx = 0; tx < kTilesX; tx++) {
						if (!changed[size_t(ty) * kTilesX + tx]) {
							continue;
						}
						const uint32_t first = tx;
						while (tx < kTilesX && changed[size_t(ty) * kTilesX + tx]) {
							changed[size_t(ty) * kTilesX + tx++] = false;
						}
						const auto out = Out(first * 128u, ty * 128u, uint64_t(tx) * 128u, uint64_t(ty + 1u) * 128u, 1);
						if (!out.Empty()) {
							Scale(snap, out);
							Add(out);
						}
					}
				}
				live = live_n;
			}
			seen  = seq;
			shown = live_n;
			m_live.store(live_n, std::memory_order_release);
		}
		munmap(snap, kBytes);
	}

	[[nodiscard]] MenuRect Out(uint64_t x0, uint64_t y0, uint64_t x1, uint64_t y1, uint32_t more) const {
		x1 = std::min<uint64_t>(x1, kW);
		y1 = std::min<uint64_t>(y1, kH);
		MenuRect r;
		r.x0 = uint32_t(std::min<uint64_t>(x0 * width / kW, width));
		r.y0 = uint32_t(std::min<uint64_t>(y0 * height / kH, height));
		r.x0 -= std::min(r.x0, more);
		r.y0 -= std::min(r.y0, more);
		r.x1 = uint32_t(std::min<uint64_t>((x1 * width + kW - 1) / kW + more, width));
		r.y1 = uint32_t(std::min<uint64_t>((y1 * height + kH - 1) / kH + more, height));
		return r;
	}

	void Add(const MenuRect& r) {
		for (auto& d: dirty) {
			if (d.x0 == r.x0 && d.x1 == r.x1 && r.y0 <= d.y1 && d.y0 <= r.y1) {
				d.y0 = std::min(d.y0, r.y0);
				d.y1 = std::max(d.y1, r.y1);
				return;
			}
		}
		dirty.push_back(r);
	}

	void Scale(const uint8_t* snap, const MenuRect& o) {
		for (uint32_t y = o.y0; y < o.y1; y++) {
			const auto& vy  = m_ty[y];
			auto*       row = pixels.data() + size_t(y) * width;
			for (uint32_t x = o.x0; x < o.x1; x++) {
				const auto& vx = m_tx[x];
				uint32_t    r = 0, g = 0, b = 0, a = 0;
				for (uint32_t j = 0; j < vy.n; j++) {
					for (uint32_t i = 0; i < vx.n; i++) {
						const uint32_t sx = vx.src[i], sy = vy.src[j], w = uint32_t(vx.w[i]) * vy.w[j];
						uint32_t       p;
						std::memcpy(&p, snap + ((m_xo[sx] & 0xFFFF0000u) + m_yb[sy] + ((m_xo[sx] ^ m_yo[sy]) & 0xFFFFu)), 4);
						r += (p & 0xFFu) * w;
						g += (p >> 8u & 0xFFu) * w;
						b += (p >> 16u & 0xFFu) * w;
						a += (p >> 24u) * w;
					}
				}
				// the menu's colours carry their alpha already; ImGui's blending wants them without
				const auto c = [a](uint32_t v) { return std::min<uint32_t>(uint32_t((uint64_t(v) * 255u + a / 2u) / a), 255u); };
				row[x] = a < 32768u ? 0u : c(r) | c(g) << 8u | c(b) << 16u | std::min((a + 32768u) >> 16u, 255u) << 24u;
			}
		}
	}

	std::once_flag                 m_once;
	std::atomic<uint32_t>          m_live {0};
	std::atomic<uint64_t>          m_wanted {0};
	ino_t                          m_inode = 0;
	std::array<uint32_t, kW>       m_xo {};
	std::array<uint32_t, kH>       m_yb {}, m_yo {};
	std::vector<Taps>              m_tx, m_ty;
};

// The Vulkan side, on the present thread. Dropped (ReleaseVulkan) with the other overlay objects, the GPU idle.
class MenuShmLayer {
public:
	explicit MenuShmLayer(GraphicContext& graphics): m_graphics(graphics) {}
	~MenuShmLayer() { Release(); }
	KYTY_CLASS_NO_COPY(MenuShmLayer);

	void Prepare(vk::Extent2D extent) {
		auto& reader = MenuShmReader::Get();
		reader.SetExtent(extent.width, extent.height);
		if (!reader.Visible() || m_failed) {
			return;
		}
		if (m_image == nullptr || m_image->image.extent.width != extent.width || m_image->image.extent.height != extent.height) {
			if (m_image != nullptr) {
				m_old.push_back(std::move(m_image)); // frames in flight may still read it
			}
			m_copies.clear();
			m_live = 0;
			if (!Create(extent)) {
				m_failed = true;
				std::fprintf(stderr, "menu overlay: no memory for the picture, the menu is not drawn\n");
				return;
			}
			m_all = true;
		}
		if (std::unique_lock lock(reader.mutex, std::try_to_lock);
		    lock.owns_lock() && reader.width == extent.width && reader.height == extent.height) {
			if (std::exchange(m_all, false)) {
				reader.dirty.assign(reader.elems.begin(), reader.elems.end());
			}
			while (!reader.dirty.empty()) {
				auto& r = reader.dirty.back();
				if (r.Empty()) {
					reader.dirty.pop_back();
					continue;
				}
				const size_t   line = size_t(r.x1 - r.x0) * 4u;
				const uint32_t rows = uint32_t(std::min<size_t>(r.y1 - r.y0, Room(line) / line));
				if (rows == 0) {
					break; // the ring is in use by frames in flight: the rest goes up with the next one
				}
				vk::BufferImageCopy copy {};
				copy.bufferOffset     = m_head;
				copy.imageSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1};
				copy.imageOffset      = vk::Offset3D {int32_t(r.x0), int32_t(r.y0), 0};
				copy.imageExtent      = vk::Extent3D {r.x1 - r.x0, rows, 1};
				for (uint32_t y = 0; y < rows; y++) {
					std::memcpy(m_image->mapped + m_head + y * line, reader.pixels.data() + size_t(r.y0 + y) * reader.width + r.x0, line);
				}
				m_head += line * rows;
				m_used[m_frame % kFrames] += line * rows;
				m_copies.push_back(copy);
				r.y0 += rows;
			}
			if (reader.dirty.empty()) {
				m_live  = reader.live;
				m_elems = reader.elems;
			}
		}
		Draw(extent);
	}

	void Record(vk::CommandBuffer command) {
		if (m_image == nullptr || (m_copies.empty() && m_image->ready)) {
			return;
		}
		vmaFlushAllocation(m_graphics.allocator, m_image->staging_allocation, 0, VK_WHOLE_SIZE);
		vk::ImageMemoryBarrier barrier {};
		barrier.srcAccessMask       = m_image->ready ? vk::AccessFlagBits::eShaderRead : vk::AccessFlags {};
		barrier.dstAccessMask       = vk::AccessFlagBits::eTransferWrite;
		barrier.oldLayout           = m_image->ready ? vk::ImageLayout::eShaderReadOnlyOptimal : vk::ImageLayout::eUndefined;
		barrier.newLayout           = vk::ImageLayout::eTransferDstOptimal;
		barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		barrier.image               = m_image->image.image;
		barrier.subresourceRange    = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
		command.pipelineBarrier(m_image->ready ? vk::PipelineStageFlagBits::eFragmentShader : vk::PipelineStageFlagBits::eTopOfPipe,
		                        vk::PipelineStageFlagBits::eTransfer, {}, 0, nullptr, 0, nullptr, 1, &barrier);
		if (!m_image->ready) {
			const vk::ClearColorValue clear {};
			command.clearColorImage(m_image->image.image, vk::ImageLayout::eTransferDstOptimal, &clear, 1, &barrier.subresourceRange);
			vk::MemoryBarrier then {};
			then.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
			then.dstAccessMask = vk::AccessFlagBits::eTransferWrite;
			command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eTransfer, {}, 1, &then, 0, nullptr, 0, nullptr);
		}
		for (const auto& copy: m_copies) { // one by one: neighbouring rectangles share a line of pixels, equal in both
			command.copyBufferToImage(m_image->staging, m_image->image.image, vk::ImageLayout::eTransferDstOptimal, 1, &copy);
		}
		barrier.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
		barrier.dstAccessMask = vk::AccessFlagBits::eShaderRead;
		barrier.oldLayout     = vk::ImageLayout::eTransferDstOptimal;
		barrier.newLayout     = vk::ImageLayout::eShaderReadOnlyOptimal;
		command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eFragmentShader, {}, 0, nullptr, 0, nullptr, 1, &barrier);
		m_image->ready = true;
		m_copies.clear();
	}

	// Once per drawn image: what was written kFrames images ago is free again (the swapchain holds far fewer).
	void NextFrame() { m_used[++m_frame % kFrames] = 0; }

	void Release() {
		m_image.reset();
		m_old.clear();
		m_copies.clear();
		m_used = {};
		m_head = 0;
		m_live = 0;
	}

private:
	static constexpr size_t kRing = 24u << 20u, kFrames = 12;

	struct Image {
		explicit Image(GraphicContext& g): graphics(g) {}
		~Image() {
			if (descriptor != VK_NULL_HANDLE) {
				ImGui_ImplVulkan_RemoveTexture(descriptor);
			}
			graphics.device.destroyImageView(view, nullptr);
			if (image.image != nullptr) {
				graphics.DeleteImage(image);
			}
			if (staging != VK_NULL_HANDLE) {
				vmaDestroyBuffer(graphics.allocator, staging, staging_allocation);
			}
		}
		KYTY_CLASS_NO_COPY(Image);
		GraphicContext& graphics;
		VulkanImage     image;
		vk::ImageView   view               = nullptr;
		VkDescriptorSet descriptor         = VK_NULL_HANDLE;
		VkBuffer        staging            = VK_NULL_HANDLE;
		VmaAllocation   staging_allocation = nullptr;
		uint8_t*        mapped             = nullptr;
		bool            ready              = false;
	};

	bool Create(vk::Extent2D extent) {
		auto                 made = std::make_unique<Image>(m_graphics);
		vk::BufferCreateInfo buffer {};
		buffer.size  = kRing;
		buffer.usage = vk::BufferUsageFlagBits::eTransferSrc;
		VmaAllocationCreateInfo allocation {};
		allocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
		allocation.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
		VmaAllocationInfo mapped {};
		if (vmaCreateBuffer(m_graphics.allocator, static_cast<const VkBufferCreateInfo*>(buffer), &allocation, &made->staging,
		                    &made->staging_allocation, &mapped) != VK_SUCCESS) {
			return false;
		}
		made->mapped = static_cast<uint8_t*>(mapped.pMappedData);
		vk::ImageCreateInfo image {};
		image.imageType   = vk::ImageType::e2D;
		image.extent      = vk::Extent3D {extent.width, extent.height, 1};
		image.mipLevels   = 1;
		image.arrayLayers = 1;
		image.format      = vk::Format::eR8G8B8A8Unorm;
		image.tiling      = vk::ImageTiling::eOptimal;
		image.usage       = vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled;
		image.samples     = vk::SampleCountFlagBits::e1;
		if (!m_graphics.CreateImage(image, made->image)) {
			return false;
		}
		vk::ImageViewCreateInfo view {};
		view.image            = made->image.image;
		view.viewType         = vk::ImageViewType::e2D;
		view.format           = image.format;
		view.subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
		if (m_graphics.device.createImageView(&view, nullptr, &made->view) != vk::Result::eSuccess) {
			return false;
		}
		made->descriptor = ImGui_ImplVulkan_AddTexture(static_cast<VkImageView>(made->view), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		m_image          = std::move(made);
		m_used           = {};
		m_head           = 0;
		return true;
	}

	// Bytes that can be written at m_head without touching what the last kFrames images may still read.
	size_t Room(size_t line) {
		size_t used = 0;
		for (const auto u: m_used) {
			used += u;
		}
		if (kRing - m_head < line && kRing - used >= kRing - m_head) {
			m_used[m_frame % kFrames] += kRing - m_head;
			used += kRing - m_head;
			m_head = 0;
		}
		return std::min(kRing - m_head, kRing - used);
	}

	// Every pixel under a live element once, also where two elements' rectangles overlap.
	void Draw(vk::Extent2D extent) {
		std::vector<MenuRect> on;
		std::vector<uint32_t> xs, ys;
		for (uint32_t e = 0; e < MenuShmReader::kElems; e++) {
			if ((m_live >> e & 1u) != 0 && !m_elems[e].Empty()) {
				on.push_back(m_elems[e]);
				xs.insert(xs.end(), {m_elems[e].x0, m_elems[e].x1});
				ys.insert(ys.end(), {m_elems[e].y0, m_elems[e].y1});
			}
		}
		if (on.empty()) {
			return;
		}
		std::ranges::sort(xs);
		std::ranges::sort(ys);
		auto*       draw = ImGui::GetBackgroundDrawList();
		const auto  tex  = ImTextureRef {static_cast<ImTextureID>(reinterpret_cast<uintptr_t>(m_image->descriptor))};
		const float w = float(extent.width), h = float(extent.height);
		for (size_t j = 0; j + 1 < ys.size(); j++) {
			for (size_t i = 0; i + 1 < xs.size(); i++) {
				const MenuRect c {xs[i], ys[j], xs[i + 1], ys[j + 1]};
				if (!c.Empty() && std::ranges::any_of(on, [&](const MenuRect& r) { return r.x0 <= c.x0 && c.x1 <= r.x1 && r.y0 <= c.y0 && c.y1 <= r.y1; })) {
					draw->AddImage(tex, {float(c.x0), float(c.y0)}, {float(c.x1), float(c.y1)}, {float(c.x0) / w, float(c.y0) / h},
					               {float(c.x1) / w, float(c.y1) / h});
				}
			}
		}
	}

	GraphicContext&                                 m_graphics;
	std::unique_ptr<Image>                          m_image;
	std::vector<std::unique_ptr<Image>>             m_old;
	std::vector<vk::BufferImageCopy>                m_copies;
	std::array<MenuRect, MenuShmReader::kElems>     m_elems {};
	std::array<size_t, kFrames>                     m_used {};
	size_t                                          m_head = 0, m_frame = 0;
	uint32_t                                        m_live   = 0;
	bool                                            m_all    = false;
	bool                                            m_failed = false;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_PRESENTATION_MENUSHM_H_
