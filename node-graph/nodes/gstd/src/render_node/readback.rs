use core_types::WasmNotSend;
use core_types::ops::ConvertAsync;
use core_types::runtime::Runtime;
use core_types::transform::Footprint;
use core_types::{CacheHash, Poll, RuntimeHandle, SourceId};
use futures::future::{AbortHandle, Abortable};
use glam::{DAffine2, UVec2};
use graph_craft::document::value::RenderOutputType;
use graphic_types::raster_types::{CPU, Raster, Texture};
use rendering::backend::RenderBackend;
use rendering::pdf::{PdfImages, PdfPage, render_pdf_document};
use rendering::{Render, RenderParams, SvgRender, SvgRenderOutput};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use wgpu_executor::WgpuExecutor;

/// The latest SVG of content drawing only the part of it in view, which evaluations for the same content and view (like those its readbacks wake) reuse,
/// keeping the IDs of its placeholders as content drawing all of itself keeps those of its cached intermediate SVG.
#[derive(Clone, Debug, Default)]
pub struct SvgInViewSlot(Arc<Mutex<Option<SvgInView>>>);

struct SvgInView {
	content: Weak<dyn Render + Send + Sync>,
	/// Hashes the render parameters, which hold the view.
	key: u64,
	output: Arc<SvgRenderOutput>,
}

impl std::fmt::Debug for SvgInView {
	fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		formatter.debug_struct("SvgInView").field("key", &self.key).finish_non_exhaustive()
	}
}

impl SvgInViewSlot {
	fn lock(&self) -> MutexGuard<'_, Option<SvgInView>> {
		self.0.lock().unwrap_or_else(PoisonError::into_inner)
	}

	/// Drops the latest SVG.
	pub fn clear(&self) {
		*self.lock() = None;
	}

	/// The SVG of the `content` drawn with the `render_params` that give it its view, drawn again only for other content or parameters.
	pub fn render(&self, content: &Arc<dyn Render + Send + Sync>, render_params: &RenderParams) -> Arc<SvgRenderOutput> {
		let mut hasher = DefaultHasher::new();
		render_params.cache_hash(&mut hasher);
		let key = hasher.finish();

		let mut latest = self.lock();
		if let Some(latest) = latest.as_ref().filter(|latest| latest.key == key && Weak::ptr_eq(&latest.content, &Arc::downgrade(content))) {
			return latest.output.clone();
		}

		let mut render = SvgRender::new();
		content.render_svg(&mut render, render_params);
		let output = Arc::new(SvgRenderOutput::from(render));
		*latest = Some(SvgInView {
			content: Arc::downgrade(content),
			key,
			output: output.clone(),
		});
		output
	}
}

/// The latest SVG or PDF render that needs maps and images from the GPU, kept across the render node's evaluations while a task reads them back.
/// A render of other content or for another view replaces it, cancelling the readback still underway for the one it replaced.
#[derive(Clone, Debug, Default)]
pub struct ReadbackSlot(Arc<Mutex<Option<Readback>>>);

#[derive(Debug)]
struct Readback {
	key: u64,
	/// The content rendered, where the key alone doesn't tell it apart, held weakly so its allocation can't go to other content meanwhile.
	content: Option<Weak<dyn Render + Send + Sync>>,
	finished: Option<RenderOutputType>,
	task: AbortHandle,
}

impl Drop for Readback {
	fn drop(&mut self) {
		self.task.abort();
	}
}

impl Readback {
	/// Whether this is the readback of the render `key` names, of the `content` if given.
	fn is(&self, key: u64, content: Option<&Weak<dyn Render + Send + Sync>>) -> bool {
		let same_content = match (&self.content, content) {
			(Some(own), Some(content)) => Weak::ptr_eq(own, content),
			(own, content) => own.is_none() && content.is_none(),
		};
		self.key == key && same_content
	}
}

impl ReadbackSlot {
	fn lock(&self) -> MutexGuard<'_, Option<Readback>> {
		self.0.lock().unwrap_or_else(PoisonError::into_inner)
	}

	/// Drops the latest render, cancelling its readback if it's underway.
	pub fn clear(&self) {
		*self.lock() = None;
	}

	/// The SVG `output` with the maps and images the GPU renders for it in place of their placeholders, partial with the placeholders while a task reads them back.
	/// The task landing evaluates the render node again through its `source`.
	pub fn poll(&self, output: SvgRenderOutput, footprint: Footprint, executor: Option<WgpuExecutor>, runtime: &RuntimeHandle, source: SourceId) -> Poll<RenderOutputType> {
		let svg = output.svg;
		let image_data: Vec<_> = output.image_data.into_iter().collect();

		if output.effect_maps.is_empty() && output.deferred_images.is_empty() {
			self.clear();
			return Poll::Final(RenderOutputType::Svg { svg, image_data });
		}

		// Evaluations of one render reuse its cached intermediate SVG, and the IDs generated for it set the key apart from other renders
		let mut hasher = DefaultHasher::new();
		svg.hash(&mut hasher);
		footprint.cache_hash(&mut hasher);
		let key = hasher.finish();

		let partial = RenderOutputType::Svg {
			svg: svg.clone(),
			image_data: image_data.clone(),
		};
		self.poll_readback(key, None, partial, runtime, source, || {
			let executor = executor?;
			let effect_maps = executor.render_effect_maps(&output.effect_maps, footprint);
			let deferred_images = executor.render_deferred_svg_images(&output.deferred_images, footprint);
			if effect_maps.is_empty() && deferred_images.is_empty() {
				return None;
			}

			let (mut svg, mut image_data) = (svg, image_data);
			Some(async move {
				executor.resolve_effect_maps(&mut svg, effect_maps).await;
				executor.resolve_deferred_svg_images(&mut svg, &mut image_data, deferred_images).await;
				RenderOutputType::Svg { svg, image_data }
			})
		})
	}

	/// The PDF of `content` with the images the GPU renders of what the PDF can't draw itself, partial without them while a task reads them back.
	/// The task landing evaluates the render node again through its `source`.
	pub fn poll_pdf(
		&self,
		content: Arc<dyn Render + Send + Sync>,
		page: PdfPage,
		render_params: RenderParams,
		executor: Option<WgpuExecutor>,
		runtime: &RuntimeHandle,
		source: SourceId,
	) -> Poll<RenderOutputType> {
		let mut counted = CountedImages::default();
		let pdf = match render_pdf_document(content.as_ref(), &page, &render_params, &mut counted) {
			Ok(pdf) => pdf,
			Err(error) => return Poll::error(error),
		};
		if counted.0 == 0 {
			self.clear();
			return Poll::Final(RenderOutputType::Pdf { data: pdf });
		}

		// The document without its images and the content it's of set the key apart from other renders, since an edit to what only the images show leaves the document the same
		let mut hasher = DefaultHasher::new();
		pdf.hash(&mut hasher);
		page.size.to_array().map(f64::to_bits).hash(&mut hasher);
		page.transform.to_cols_array().map(f64::to_bits).hash(&mut hasher);
		page.raster_scale.to_bits().hash(&mut hasher);
		let key = hasher.finish();

		let partial = RenderOutputType::Pdf { data: pdf.clone() };
		self.poll_readback(key, Some(Arc::downgrade(&content)), partial, runtime, source, || {
			let executor = executor?;
			let mut rendered = RenderedImages {
				executor: &executor,
				textures: Vec::new(),
			};
			if let Err(error) = render_pdf_document(content.as_ref(), &page, &render_params, &mut rendered) {
				log::error!("{error}");
				return None;
			}
			let textures = rendered.textures;

			Some(async move {
				let mut rasters = Vec::with_capacity(textures.len());
				for texture in textures {
					let raster = match texture {
						Some(texture) => Some(Raster::new_gpu(texture).convert(Footprint::BOUNDLESS, executor.clone()).await),
						None => None,
					};
					rasters.push(raster);
				}

				match render_pdf_document(content.as_ref(), &page, &render_params, &mut ReadBackImages(rasters.into_iter())) {
					Ok(data) => RenderOutputType::Pdf { data },
					// The document without the images is the most there is to export
					Err(error) => {
						log::error!("{error}");
						RenderOutputType::Pdf { data: pdf }
					}
				}
			})
		})
	}

	/// The finished output of the render `key` names, of the `content` if given, starting its readback with `start` the first time it's polled, and `partial` until the readback lands.
	/// Without a readback to start, `partial` is all there is to the render.
	fn poll_readback<F>(
		&self,
		key: u64,
		content: Option<Weak<dyn Render + Send + Sync>>,
		partial: RenderOutputType,
		runtime: &RuntimeHandle,
		source: SourceId,
		start: impl FnOnce() -> Option<F>,
	) -> Poll<RenderOutputType>
	where
		F: Future<Output = RenderOutputType> + WasmNotSend + 'static,
	{
		if self.lock().as_ref().is_none_or(|readback| !readback.is(key, content.as_ref())) {
			let Some(readback) = start() else {
				self.clear();
				return Poll::Final(partial);
			};

			let (task, registration) = AbortHandle::new_pair();
			*self.lock() = Some(Readback {
				key,
				content: content.clone(),
				finished: None,
				task,
			});

			// Held weakly, the slot is dropped along with the render node, which cancels the readback
			let slot = Arc::downgrade(&self.0);
			let task_content = content.clone();
			runtime.spawn(
				source,
				Box::pin(async move {
					if let Ok(finished) = Abortable::new(readback, registration).await
						&& let Some(slot) = slot.upgrade().map(ReadbackSlot)
						&& let Some(readback) = slot.lock().as_mut().filter(|readback| readback.is(key, task_content.as_ref()))
					{
						readback.finished = Some(finished);
					}
				}),
			);
		}

		let finished = self
			.lock()
			.as_ref()
			.filter(|readback| readback.is(key, content.as_ref()))
			.and_then(|readback| readback.finished.clone());
		match finished {
			Some(finished) => Poll::Final(finished),
			None => Poll::Partial(partial),
		}
	}
}

/// Counts the images a PDF asks for, without any to give it.
#[derive(Default)]
struct CountedImages(usize);

impl PdfImages for CountedImages {
	fn image(&mut self, _size: UVec2, _view: DAffine2, _draw: &mut dyn FnMut(&mut dyn RenderBackend)) -> Option<Raster<CPU>> {
		self.0 += 1;
		None
	}
}

/// Renders the images a PDF asks for on the GPU, for reading back before the PDF is drawn again.
struct RenderedImages<'a> {
	executor: &'a WgpuExecutor,
	/// The images in the order they're asked for, with `None` for one that failed to render.
	textures: Vec<Option<Texture>>,
}

impl PdfImages for RenderedImages<'_> {
	fn image(&mut self, size: UVec2, view: DAffine2, draw: &mut dyn FnMut(&mut dyn RenderBackend)) -> Option<Raster<CPU>> {
		let texture = match self.executor.render_vello(size, view, &mut |scene| draw(scene)) {
			Ok(texture) => Some(texture),
			Err(error) => {
				log::error!("Failed to render an image of content a PDF can't draw itself: {error}");
				None
			}
		};
		self.textures.push(texture);
		None
	}
}

/// The images read back for a PDF, in the order it asks for them.
struct ReadBackImages(std::vec::IntoIter<Option<Raster<CPU>>>);

impl PdfImages for ReadBackImages {
	fn image(&mut self, _size: UVec2, _view: DAffine2, _draw: &mut dyn FnMut(&mut dyn RenderBackend)) -> Option<Raster<CPU>> {
		self.0.next().flatten()
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use core_types::blending::BlendMode;
	use core_types::list::{Item, List};
	use core_types::runtime::{AsyncRuntime, Spawn, Task};
	use core_types::{ATTR_TRANSFORM, Color};
	use glam::{DAffine2, DVec2, UVec2};
	use graphic_types::raster_types::{Image, Raster};
	use graphic_types::{Adjustment, Effect, EffectOperation, stamp_effect};
	use rendering::{Render, RenderParams, SvgRender};

	/// Holds the tasks the runtime spawns until a test runs them.
	#[derive(Default)]
	struct HeldTasks(Mutex<Vec<Task>>);

	impl Spawn for HeldTasks {
		fn spawn(&self, task: Task) {
			self.0.lock().unwrap().push(task);
		}
	}

	impl HeldTasks {
		fn take(&self) -> Vec<Task> {
			std::mem::take(&mut *self.0.lock().unwrap())
		}
	}

	/// An SVG of an orange square casting a shadow, then drained of its color by Vibrance, which no SVG filter can carry out after the shadow.
	fn deferred_svg() -> SvgRenderOutput {
		let shadow = EffectOperation::DropShadow {
			color: Color::BLACK,
			blend_mode: BlendMode::default(),
			angle: 180.,
			distance: 4.,
			spread: 0.,
			size: 0.,
			contour: Default::default(),
			knockout: true,
		};
		let mut item =
			Item::new_from_element(Raster::new_cpu(Image::new(2, 2, Color::from_gamma_srgb_channels(1., 0.5, 0., 1.)))).with_attribute(ATTR_TRANSFORM, DAffine2::from_scale(DVec2::splat(10.)));
		stamp_effect(&mut item, Effect::new(&shadow));
		stamp_effect(&mut item, Effect::new(&EffectOperation::Adjustment(Adjustment::Vibrance { vibrance: 0., saturation: -100. })));

		let mut render = SvgRender::new();
		let render_params = RenderParams {
			for_export: true,
			..Default::default()
		};
		List::new_from_item(item).render_svg(&mut render, &render_params);
		SvgRenderOutput::from(render)
	}

	/// The same render's output again, as another evaluation of the render node gets it.
	fn again(output: &SvgRenderOutput) -> SvgRenderOutput {
		SvgRenderOutput {
			svg: output.svg.clone(),
			svg_defs: output.svg_defs.clone(),
			image_data: output.image_data.clone(),
			effect_maps: output.effect_maps.clone(),
			deferred_images: output.deferred_images.clone(),
		}
	}

	/// A view of the document at the identity transform, `size` pixels across.
	fn view(size: u32) -> Footprint {
		Footprint {
			transform: DAffine2::IDENTITY,
			resolution: UVec2::splat(size),
			..Default::default()
		}
	}

	#[test]
	fn an_svg_render_is_partial_until_its_readback_lands() {
		let Some(executor) = futures::executor::block_on(WgpuExecutor::new()) else { return };
		let tasks = Arc::new(HeldTasks::default());
		let runtime = AsyncRuntime::new(tasks.clone());
		let slot = ReadbackSlot::default();
		let output = deferred_svg();
		let poll = || slot.poll(again(&output), view(32), Some(executor.clone()), &runtime.handle(), SourceId(1));

		// Until the readback lands, the SVG keeps its placeholders, and evaluating the same render again doesn't read it back again
		for _ in 0..2 {
			let Poll::Partial(RenderOutputType::Svg { svg, .. }) = poll() else {
				panic!("expected a partial SVG")
			};
			assert!(svg.contains("deferred-image"), "{svg}");
		}
		let spawned = tasks.take();
		assert_eq!(spawned.len(), 1, "the readback should be spawned once");

		spawned.into_iter().for_each(futures::executor::block_on);
		let Poll::Final(RenderOutputType::Svg { svg, .. }) = poll() else {
			panic!("expected a finished SVG")
		};
		assert!(svg.contains("data:image/png;base64,") && !svg.contains("deferred-image"), "{svg}");
	}

	#[test]
	fn evaluations_of_a_stroke_painted_in_view_draw_the_same_placeholder_so_its_readback_finishes_it() {
		use core_types::ATTR_EFFECTS;
		use core_types::list::ATTR_APPEARANCE;
		use graphic_types::vector_types::kurbo::{Rect, Shape};
		use graphic_types::vector_types::vector::style::Stroke;
		use graphic_types::{Appearance, Coverage, Effects, Graphic, NoiseDistribution, Vector};

		let Some(executor) = futures::executor::block_on(WgpuExecutor::new()) else { return };
		let tasks = Arc::new(HeldTasks::default());
		let runtime = AsyncRuntime::new(tasks.clone());
		let (slot, in_view) = (ReadbackSlot::default(), SvgInViewSlot::default());

		// A square stroked with grained red, whose endless paint draws only the part of it in view, taking the GPU's image
		let speckle = EffectOperation::Speckle {
			amount: 50.,
			distribution: NoiseDistribution::Uniform,
			monochromatic: false,
			seed: 0,
		};
		let paint = Graphic::Color(Item::new_from_element(Color::RED).with_attribute(ATTR_EFFECTS, Effects::from_operations([speckle])));
		let mut square = Vector::item_from_bezpath(&Rect::new(0., 0., 100., 100.).to_path(0.1));
		square.set_attribute(ATTR_APPEARANCE, Appearance::new_single(Coverage::new_stroke(&Stroke::new(10.)), paint));
		let content: Arc<dyn Render + Send + Sync> = Arc::new(List::new_from_item(square));

		let render_params = RenderParams {
			view: Some(view(160)),
			..Default::default()
		};
		let evaluate = || {
			let output = in_view.render(&content, &render_params);
			slot.poll(again(&output), view(160), Some(executor.clone()), &runtime.handle(), SourceId(1))
		};

		// The first evaluation draws the stroke's placeholder and reads its image back
		assert!(matches!(evaluate(), Poll::Partial(_)));
		tasks.take().into_iter().for_each(futures::executor::block_on);

		// The evaluation the readback wakes draws the same placeholder, which the image fills, here a canvas the view draws it to
		let Poll::Final(RenderOutputType::Svg { svg, image_data }) = evaluate() else {
			panic!("expected a finished SVG")
		};
		assert!(!image_data.is_empty() && svg.contains("data-canvas-placeholder") && !svg.contains("deferred-image"), "{svg}");
		assert!(tasks.take().is_empty(), "nothing should be read back again");
	}

	#[test]
	fn a_pdf_render_embeds_images_of_effects_once_its_readback_lands() {
		let Some(executor) = futures::executor::block_on(WgpuExecutor::new()) else { return };
		let tasks = Arc::new(HeldTasks::default());
		let runtime = AsyncRuntime::new(tasks.clone());
		let slot = ReadbackSlot::default();

		// The orange square casting a shadow, which no PDF can draw itself
		let shadow = EffectOperation::DropShadow {
			color: Color::BLACK,
			blend_mode: BlendMode::default(),
			angle: 180.,
			distance: 4.,
			spread: 0.,
			size: 0.,
			contour: Default::default(),
			knockout: true,
		};
		let mut item =
			Item::new_from_element(Raster::new_cpu(Image::new(2, 2, Color::from_gamma_srgb_channels(1., 0.5, 0., 1.)))).with_attribute(ATTR_TRANSFORM, DAffine2::from_scale(DVec2::splat(10.)));
		stamp_effect(&mut item, Effect::new(&shadow));
		let content: Arc<dyn Render + Send + Sync> = Arc::new(List::new_from_item(item));

		let page = PdfPage::new(DVec2::splat(32.), DAffine2::IDENTITY, 1.);
		let poll = || slot.poll_pdf(content.clone(), page, RenderParams::default(), Some(executor.clone()), &runtime.handle(), SourceId(1));
		let embeds_image = |pdf: &[u8]| pdf.windows(b"/Subtype/Image".len()).any(|window| window == b"/Subtype/Image");

		// Until the readback lands, the PDF lacks the image, and evaluating the same render again doesn't read it back again
		for _ in 0..2 {
			let Poll::Partial(RenderOutputType::Pdf { data }) = poll() else {
				panic!("expected a partial PDF")
			};
			assert!(!embeds_image(&data), "the partial PDF shouldn't have the image yet");
		}
		let spawned = tasks.take();
		assert_eq!(spawned.len(), 1, "the readback should be spawned once");

		spawned.into_iter().for_each(futures::executor::block_on);
		let Poll::Final(RenderOutputType::Pdf { data }) = poll() else { panic!("expected a finished PDF") };
		assert!(embeds_image(&data), "the finished PDF should embed the image of the square and its shadow");
	}

	#[test]
	fn a_pdf_of_content_whose_effects_change_reads_its_images_back_again() {
		let Some(executor) = futures::executor::block_on(WgpuExecutor::new()) else { return };
		let tasks = Arc::new(HeldTasks::default());
		let runtime = AsyncRuntime::new(tasks.clone());
		let slot = ReadbackSlot::default();

		// A square casting a shadow of `color`, which only the PDF's image shows
		let shadowed = |color: Color| -> Arc<dyn Render + Send + Sync> {
			let shadow = EffectOperation::DropShadow {
				color,
				blend_mode: BlendMode::default(),
				angle: 180.,
				distance: 4.,
				spread: 0.,
				size: 0.,
				contour: Default::default(),
				knockout: true,
			};
			let mut item = Item::new_from_element(Raster::new_cpu(Image::new(2, 2, Color::WHITE))).with_attribute(ATTR_TRANSFORM, DAffine2::from_scale(DVec2::splat(10.)));
			stamp_effect(&mut item, Effect::new(&shadow));
			Arc::new(List::new_from_item(item))
		};
		let page = PdfPage::new(DVec2::splat(32.), DAffine2::IDENTITY, 1.);
		let poll = |content: &Arc<dyn Render + Send + Sync>| slot.poll_pdf(content.clone(), page, RenderParams::default(), Some(executor.clone()), &runtime.handle(), SourceId(1));

		let black = shadowed(Color::BLACK);
		assert!(matches!(poll(&black), Poll::Partial(_)));
		tasks.take().into_iter().for_each(futures::executor::block_on);
		assert!(matches!(poll(&black), Poll::Final(_)), "the first content's images should have landed");

		// Another shadow color leaves the PDF without its images the same, yet the edited content waits for images of its own
		let red = shadowed(Color::RED);
		assert!(matches!(poll(&red), Poll::Partial(_)), "the edited content shouldn't take the earlier images");
		assert_eq!(tasks.take().len(), 1, "the edited content's images should be read back");
	}

	#[test]
	fn a_render_for_another_view_cancels_the_readback_of_the_one_it_replaces() {
		let Some(executor) = futures::executor::block_on(WgpuExecutor::new()) else { return };
		let tasks = Arc::new(HeldTasks::default());
		let runtime = AsyncRuntime::new(tasks.clone());
		let slot = ReadbackSlot::default();
		let output = deferred_svg();
		let poll = |size| slot.poll(again(&output), view(size), Some(executor.clone()), &runtime.handle(), SourceId(1));

		assert!(matches!(poll(32), Poll::Partial(_)));
		assert!(matches!(poll(64), Poll::Partial(_)));
		let spawned = tasks.take();
		assert_eq!(spawned.len(), 2);

		// The first view's readback, cancelled, leaves nothing finished, so that view reads back anew
		let mut spawned = spawned.into_iter();
		futures::executor::block_on(spawned.next().unwrap());
		assert!(matches!(poll(32), Poll::Partial(_)), "the cancelled readback shouldn't finish its view");
		assert_eq!(tasks.take().len(), 1, "the first view should be read back anew");

		// The second view's readback was cancelled in turn by the first view replacing it
		futures::executor::block_on(spawned.next().unwrap());
		assert!(matches!(poll(64), Poll::Partial(_)), "the second view should be read back anew too");
	}

	#[test]
	fn a_readback_underway_is_cancelled_once_its_slot_is_dropped() {
		let Some(executor) = futures::executor::block_on(WgpuExecutor::new()) else { return };
		let tasks = Arc::new(HeldTasks::default());
		let runtime = AsyncRuntime::new(tasks.clone());
		let slot = ReadbackSlot::default();

		let render = slot.poll(deferred_svg(), view(32), Some(executor), &runtime.handle(), SourceId(1));
		assert!(matches!(render, Poll::Partial(_)));
		let readback = slot.lock().as_ref().unwrap().task.clone();

		// A render node that's removed drops its slot while the task reading back for it is still to run
		drop(slot);
		assert!(readback.is_aborted(), "the task shouldn't keep the readback of a removed render node going");
		tasks.take().into_iter().for_each(futures::executor::block_on);
	}
}
