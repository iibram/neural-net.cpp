#include "net.hpp"

#include <algorithm>
#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <cctype>
#include <chrono>
#include <format>
#include <cmath>


// ===============================================================================================================================================================
// ===============================================================================================================================================================
// 																		STRUCT: L A Y E R
// ===============================================================================================================================================================
// ===============================================================================================================================================================

/**
 * @brief Constructs a Net::Layer.
 * @note Layers are from the 1st hidden layer to output layer. Input is not a layer.
 *
 * @param in_size Predecessor neuron count.
 * @param out_size Neuron count of this layer.
 * @param act_fn Activation function of this layer.
 * @param rnd_dvc A custom random device based on LFSR.
 */
Net::Layer::Layer(size_t in_size, size_t out_size, Activation act_fn, RandomDevice::LFSR& rnd_dvc)
	: in_size(in_size), out_size(out_size),
	  weights(in_size * out_size),
	  bias(out_size), z(out_size), avg_loss(out_size), act_fn(act_fn)
{
	reset_values(rnd_dvc);
}

// ======================================================================= IN TEST =========================================================================
// Net::Layer::Layer(size_t in_size, size_t out_size, Activation act_fn, RandomDevice::LFSR& rnd_dvc) : in_size(in_size), out_size(out_size), act_fn(act_fn)
// {
// 	CHUNK_N			  = (out_size + 3) >> 2;			// auto ceil (out_size / 4)
// 	const size_t SIZE = CHUNK_N << 2;					// * CHUNKSIZE

// 	weights.resize(in_size * SIZE);
// 	avg_loss.resize(SIZE);
// 	bias.resize(SIZE);
// 	z.resize(SIZE);

// 	reset_values(rnd_dvc);
// }

/**
 * @brief Initializes/Resets the incoming weights to this layer and the bias of each neuron.
 *
 * @param rnd_dvc A custom random device based on LFSR.
 */
void Net::Layer::reset_values(RandomDevice::LFSR& rnd_dvc)
{
	// =========================== ALTERNATIVE ===========================
	// const float base  = (act_fn == Activation::ReLU) ? 2.0f : 1.0f;
	// const float limit = std::sqrt(base / static_cast<float>(in_size));

	// std::uniform_real_distribution<float> dist(-limit, limit);
	// rnd_dvc.salten_lfsr();

	// for (float& w : weights)
	// 	w = dist(rnd_dvc);
	// -------------------------------------------------------------------

	const float base  = (act_fn == Activation::ReLU) ? 2.0f : 1.0f;
	const float scale = std::sqrt((3.0f * base) / static_cast<float>(in_size));			   // the variance of a uniform(-scale, scale) is scale^2 / 3

	rnd_dvc.salten_lfsr();
	for (float& w : weights)
		w = scale * rnd_dvc.to_signed_float(rnd_dvc.next_lfsr32());

	std::ranges::fill(avg_loss, 0.0f);
	std::ranges::fill(bias, 1.0f);
	std::ranges::fill(z, 0.0f);
}

/**
 * @brief Processes the forward pass to this layer.
 *
 * @param input Input or Z to each neurons of this layer.
 */
void Net::Layer::pass_forward(const std::vector<float>& inputs)
{
	for (size_t n = 0; n < out_size; ++n)				// --> for each neuron in this layer
	{
		avg_loss[n]	  = 0.0f;							// reset avg_loss for next backprop
		z[n]		  = bias[n];						// preset z with bias
		size_t offset = n * in_size;					// 1D weights vector offset

		for (size_t i = 0; i < in_size; ++i)			// --> for each input to this neuron
			z[n] += (weights[offset + i] * inputs[i]);

		z[n] = activate(z[n], act_fn);
	}

	// ====================================== IN TEST ========================================

	// for (size_t n0 = 0; n0 < CHUNK_N; n0 += CHUNKSIZE)
	// {
	// 	size_t n1 = n0 + 1, n2 = n0 + 2, n3 = n0 + 3;

	// 	// reset avg_loss for next backprop
	// 	avg_loss[n0] = 0.0f;
	// 	avg_loss[n1] = 0.0f;
	// 	avg_loss[n2] = 0.0f;
	// 	avg_loss[n3] = 0.0f;

	// 	// preset z with bias
	// 	z[n0] = bias[n0];
	// 	z[n1] = bias[n1];
	// 	z[n2] = bias[n2];
	// 	z[n3] = bias[n3];

	// 	// 1D weights vector offsets
	// 	size_t off0 = n0 * in_size;
	// 	size_t off1 = n1 * in_size;
	// 	size_t off2 = n2 * in_size;
	// 	size_t off3 = n3 * in_size;

	// 	for (size_t i = 0; i < in_size; ++i)			// --> for each input to this neuron
	// 	{
	// 		z[n0] += weights[off0 + i] * inputs[i];
	// 		z[n1] += weights[off1 + i] * inputs[i];
	// 		z[n2] += weights[off2 + i] * inputs[i];
	// 		z[n3] += weights[off3 + i] * inputs[i];
	// 	}

	// 	z[n0] = activate(z[n0], act_fn);
	// 	z[n1] = activate(z[n1], act_fn);
	// 	z[n2] = activate(z[n2], act_fn);
	// 	z[n3] = activate(z[n3], act_fn);
	// }
}

/**
 * @brief Processes the backpropagation: Just for the 1st hidden layer.
 *
 * @param input Input to each neurons of this layer.
 */
void Net::Layer::back_prop(const std::vector<float>& inputs)
{
	for (size_t n = 0; n < out_size; ++n)							   // --> for each neuron in this layer
	{
		const size_t offset = n * in_size;							   // 1D weights vector offset
		avg_loss[n] *= activate_deriv(z[n], act_fn);				   // derivate activation for this neuron
		const float avg_loss_LR = avg_loss[n] * LEARN_RATE;			   // performance boost (1 mult instead of in_size + 1)

		for (size_t i = 0; i < in_size; ++i)						   // --> for each input to this neuron
		{
			weights[offset + i] += inputs[i] * avg_loss_LR;			   // weights[offset + i] += inputs[i] * avg_loss[n] * LEARN_RATE;
		}
		bias[n] += avg_loss_LR;										   // bias[n] += 1.0f * avg_loss[n] * LEARN_RATE;
	}
}

/**
 * @brief Processes the backpropagation: For all hidden layers, except 1st hidden layer.
 *
 * @param pred Predecessor hidden layer.
 */
void Net::Layer::back_prop(Layer& pred)
{
	for (size_t n = 0; n < out_size; ++n)									  // --> for each neuron in this layer
	{
		size_t offset = n * in_size;										  // 1D weights vector offset
		avg_loss[n] *= activate_deriv(z[n], act_fn);						  // derivate activation for this neuron
		const float avg_loss_LR = avg_loss[n] * LEARN_RATE;					  // performance boost (1 mult instead of in_size + 1)

		for (size_t i = 0; i < in_size; ++i)								  // --> for each input to this neuron
		{
			pred.avg_loss[i] += weights[offset + i] * avg_loss[n];			  // calc by latest weights, then update weights
			weights[offset + i] += pred.z[i] * avg_loss_LR;					  // BEFORE: weights[offset + i] += pred.z[i] * avg_loss[n] * LEARN_RATE;
		}
		bias[n] += avg_loss_LR;												  // BEFORE: bias[n] += 1.0f * avg_loss[n] * LEARN_RATE;
	}
}

/**
 * @brief Processes the backpropagation: Just for the output layer.
 *
 * @param pred The very last hidden layer.
 * @param targets The target values for each output neuron.
 * @param oss An `std::ostringstream` for adding infos of the output neurons.
 * @param log_oss When `true` -> info will be written into the provided `oss`.
 * @return `float` Average loss of all output neurons.
 */
float Net::Layer::back_prop(Layer& pred, const std::vector<float>& targets, std::ostringstream& oss, const bool log_oss)
{
	std::vector<float> out_loss(out_size);
	float max_out_loss = 0.0f;												  // max loss of all output neurons

	for (size_t n = 0; n < out_size; ++n)									  // --> for each neuron in the output layer
	{
		out_loss[n]				 = targets[n] - z[n];						  // loss of each output neuron
		const float tmp_out_loss = fast_fabs(out_loss[n]);					  // fast custom abs(float) -> for `THRESHOLD` check
		if (tmp_out_loss > max_out_loss)
			max_out_loss = tmp_out_loss;									  // update max_out_loss

		size_t offset = n * in_size;										  // 1D weights vector offset
		avg_loss[n] *= activate_deriv(z[n], act_fn);						  // derivate activation for this neuron
		const float out_loss_LR = out_loss[n] * LEARN_RATE;					  // performance boost (1 mult instead of in_size + 1)

		for (size_t i = 0; i < in_size; ++i)								  // --> for each input to this Neuron
		{
			pred.avg_loss[i] += weights[offset + i] * out_loss[n];			  // calc by latest weights, then update weights
			weights[offset + i] += pred.z[i] * out_loss_LR;					  // BEFORE: weights[offset + i] += pred.z[i] * out_loss[n] * LEARN_RATE;
		}
		bias[n] += out_loss_LR;												  // BEFORE: bias[n] += 1.0f * out_loss[n] * LEARN_RATE;
	}

	if (log_oss)			// if this epoch is to LOG
	{
		oss << std::format(FMT_OUT, z, Net::FMT_DECS);
		oss << std::format(FMT_LOSS, out_loss, Net::FMT_DECS);
	}

	return max_out_loss;
}

/**
 * @brief Performs and returns the corresponding activation value of the passed neurons Z-value.
 *
 * @param z The neurons Z-value to perform its activation.
 * @param act The activation function of the layer where this neuron resides.
 * @return The resulting `float` Z-value activated or not.
 */
float Net::Layer::activate(float z, Activation act)
{
	switch (act)
	{
		case Activation::ReLU:
			return z > 0.0f ? z : 0.0f;
		case Activation::Sigmoid:
			return 1.0f / (1.0f + std::exp(-z));
		case Activation::Linear:
		default:				 return z;
	}
	return z;
}

/**
 * @brief Performs and returns the corresponding derivated activation value of the passed neurons Z-value.
 *
 * @param z The neurons Z-value to perform its derivated activation.
 * @param act The activation function of the layer where this neuron resides.
 * @return The resulting `float` Z-value activated or not.
 */
float Net::Layer::activate_deriv(float z, Activation act)
{
	switch (act)
	{
		case Activation::ReLU:
			return z > 0.0f ? 1.0f : 0.0f;
		case Activation::Sigmoid:
			return z * (1.0f - z);
		case Activation::Linear:
		default:				 return 1.0f;
	}
}


// ===============================================================================================================================================================
// ===============================================================================================================================================================
// 																			CLASS: N E T
// ===============================================================================================================================================================
// ===============================================================================================================================================================

/**
 * @brief Constructs a Net object.
 *
 * @param filename The name of the .ini-file which defines the neural net to train.
 * @param EXP The `MAX_EPOCH` as exponent.
 * @param THRESHOLD The threshold which must be fallen below by each (output) neuron for a successful training.
 * @param LEARN_RATE The learing rate during the training (higher: faster but risky to overshoot minima; lower: less risky but slower).
 */
Net::Net(std::string_view filename, const uint8_t EXP, const float THRESHOLD, const float LEARN_RATE)
	: net_data_(fs::path{ PROJECT_ROOT_DIR } / "res" / "net_data" / filename)
{
	Net::EXP			= EXP;
	Net::MAX_EPOCH		= 1ULL << EXP;
	Net::THRESHOLD		= THRESHOLD;
	Net::LEARN_RATE		= LEARN_RATE;
	Net::STAGNATION_EPS = THRESHOLD * EPS_RATE;

	std::string str		 = std::to_string(THRESHOLD);
	const size_t dot_pos = str.find('.');
	str					 = str.substr(dot_pos, std::string::npos);
	uint8_t fmt_decs	 = 0;

	while (str.at(fmt_decs) < 49)
		++fmt_decs;

	Net::FMT_DECS = fmt_decs + 1;

	if (!parse_file())
	{
		std::exit(1);
	}
	control_net();
}

/**
 * @brief Builds the neural net according to its topology, starts its training and controls possible restarts of the training accoring to `state_` flags.
 *
 * @note At a restart the values of each layer (weights, bias, avg_loss, z) and the training flags (`state_`) are reset, except `FULL_OUT` which is set
 * once by the parser at the beginning. The training ends when `SUCCESS` or the `MAX_EPOCH` is hit.
 */
void Net::control_net()
{
	for (size_t i = 1; i < topology_.size(); ++i)
		layers_.push_back(Layer(topology_[i - 1], topology_[i], actFns_[i - 1], rnd_dvc_));


	uint8_t restart_cnt = 0;

	// -------------------------------------
	//		   Restart control loop
	// -------------------------------------
	while (run_training(), state_ & RESTART)
	{
		++restart_count_;
		++restart_cnt;

		if (state_ & STAGNANT)
			++stagnant_plat_;
		else
			++max_min_delta_;

		oss_.str("");
		oss_.clear();

		// LEARN_RATE reducer
		if (restart_cnt > 3)
		{
			if (LEARN_RATE > 0.0001f) Net::LEARN_RATE -= LEARN_RATE * INV_10;			 // drop the LEARN_RATE - 10%
			restart_cnt = 0;															 // reset local restart counter
		}

		// reset all `state_` flags except FULL_OUT_
		state_ &= FULL_OUT;

		for (Layer& lyr : layers_)
			lyr.reset_values(rnd_dvc_);
	}
}

/**
 * @brief Performs the whole training of the net, collects the text to output and performs the time measurement. Also detects varoius special cases while
 * training and manages clever early exits; such as successful training (max_loss < THRESHOLD), stagnations due to false minima or there is no any change
 * in the loss between two epochs. The net restarts the training automaticaly (by `build_net()`) and starts the training with different random values.
 *
 * @note Text is output by a single call at the end of the training (`print_output()`). Just selected epochs are collected to an `std::ostringstream`
 * for the later output: 1st epoch, from 2^10 and above according to `EXP` respectively `MAX_EPOCH`, when learned or at a regular ending (`MAX_EPOCH` hit).
 */
void Net::run_training()
{
	if (restart_count_ == 0) t_start_ = Clock::now();

	float max_loss = MAX_FLOAT, min_loss = MAX_FLOAT, tmp_loss = 0.0f, last_loss = 0.0f;
	size_t epoch = 1;

	// =====================================================================================================================================
	// 													E P O C H   T R A I N I N G   L O O P
	// =====================================================================================================================================
	for (epoch = 1; epoch <= MAX_EPOCH; ++epoch)
	{
		state_ &= ~LOG_OSS;
		uint8_t bit = 0;

		if (max_loss < THRESHOLD)
		{
			state_ |= SUCCESS;
			state_ |= LOG_OSS;
		}

		if (!(state_ & SUCCESS))
		{
			if (std::has_single_bit(epoch))										// exactly one bit set -> epoch is a true power of two (> 0)
			{
				bit = static_cast<uint8_t>(std::countr_zero(epoch));			// index of the set bit == exponent

				if (bit > 11)													// restart training checks only 2^12 = 4096 and higher
				{
					if ((fast_fabs(last_loss - max_loss)) < THRESHOLD) state_ |= STAGNANT;
					if ((max_loss - min_loss) >= 0.25f || state_ & STAGNANT) state_ |= RESTART;
				}

				if ((state_ & FULL_OUT) && (bit == 0 || bit > 9)) state_ |= LOG_OSS;
				last_loss = max_loss;
			}
		}
		if (state_ & RESTART) return;

		if (state_ & LOG_OSS)
			oss_ << std::format(FMT_EPOCH, epoch);

		// rnd_dvc_.salten_lfsr();											 // randomize LFSR
		std::shuffle(samples_.begin(), samples_.end(), rnd_dvc_);			 // shuffle
		max_loss = 0.0f, min_loss = MAX_FLOAT, tmp_loss = 0.0f;				 // reset measures

		// -----------------------------------------------------------------------------------------------
		// 										 The Actual Training
		// -----------------------------------------------------------------------------------------------
		for (Sample& smpl : samples_)
		{
			if (state_ & LOG_OSS)
				oss_ << std::format(FMT_INPUT, smpl.inputs, smpl.targets);

			// -------------------------------------------------------------------------------------
			// 								  F O R W A R D   P A S S
			// -------------------------------------------------------------------------------------
			// -------- Hidden Layer 0 ---------
			layers_[0].pass_forward(smpl.inputs);

			// ------ any other layer > 0 ------
			for (size_t i = 1; i < layers_.size(); ++i)
				layers_[i].pass_forward(layers_[i - 1].z);

			// -------------------------------------------------------------------------------------
			// 							  B A C K   P R O P A G A T I O N
			// -------------------------------------------------------------------------------------
			size_t last = layers_.size() - 1;

			// -------- Output layer --------
			tmp_loss = layers_[last].back_prop(layers_[last - 1], smpl.targets, oss_, (state_ & LOG_OSS));

			if (tmp_loss > max_loss) max_loss = tmp_loss;
			if (tmp_loss < min_loss) min_loss = tmp_loss;

			// ---- any Hidden layer > 0 ----
			for (size_t i = last -= 1; i > 0; --i)
				layers_[i].back_prop(layers_[i - 1]);

			// ------- Hidden Layer 0 -------
			layers_[0].back_prop(smpl.inputs);
		}
		// -----------------------------------------------------------------------------------------------

		if (state_ & SUCCESS) break;
	}
	// =====================================================================================================================================

	const auto t_stop = Clock::now();
	const double ms	  = std::chrono::duration<double, std::milli>(t_stop - t_start_).count();

	if (state_ & SUCCESS)
	{
		oss_ << std::format(FMT_SUCCESS, epoch, THRESHOLD, LEARN_RATE)
			 << std::format(FMT_TIMING, ms, (ms * INV_1000));
	}
	else
	{
		oss_ << std::format(FMT_REGULAR, MAX_EPOCH, THRESHOLD, LEARN_RATE)
			 << std::format(FMT_TIMING, ms, (ms * INV_1000));
	}

	if (restart_count_ == 0)
		oss_ << std::format(FMT_SPEED, (ms * 1000.0f / (static_cast<float>(epoch) * INV_1000)));
	else
	{
		oss_ << std::format(FMT_RESTART, restart_count_)
			 << std::format(FMT_STAGNANT, stagnant_plat_)
			 << std::format(FMT_MIN_MAX, max_min_delta_);
	}

	return print_output();
}

/**
 * @brief If the number of weights < `MAX_WEIGTHS`, appends the weights and bias values to the `oss` after the training, and prints the whole output at once.
 */
void Net::print_output()
{
	if ((state_ & FULL_OUT) && (state_ & LOG_OSS))
	{
		size_t last = layers_.size() - 1;

		oss_ << "\n";

		for (size_t l = 0; l < layers_.size(); ++l)
		{
			size_t neurons = layers_[l].out_size;
			size_t inputs  = layers_[l].in_size;

			if (l == last)
				oss_ << std::format("{}\n{:>29}{}", BAR, "output layer", BAR);
			else
				oss_ << std::format("{}\n{:>28}{:0>3}{}", BAR, "hidden layer ", l, BAR);

			for (size_t n = 0; n < neurons; ++n)			// for each neuron of this layer
			{
				size_t off = n * inputs;

				oss_ << std::format("\nneuron {:0>3} - [Bias: {:+.5f}]:\n-----------------------------\n", n, layers_[l].bias[n]);

				for (size_t i = 0; i < inputs; ++i)			   // for each input (weight) to this layer
				{
					oss_ << std::format("{:+.5f}  ", layers_[l].weights[off + i]);
				}
				oss_ << "\n";
			}
		}
	}
	oss_ << "\n";

	// the single system call to output & reset
	std::cout << oss_.str();
	oss_.str("");
	oss_.clear();
}


// ===============================================================================================================================================================
// 																	Helper Functions (class: Net)
// ===============================================================================================================================================================

/**
 * @brief Parses the current .ini-file (`net_data_`) and collects the building plan of the neural net into some small (topology_, actFns, amples_) `std::vector`s.
 * Also performs an evaluation after the parsing, which can lead to an early exit of the current run. In that case the failure is dumped to the console.
 *
 * @return `true` if the neural net is valid, `false` if not.
 */
bool Net::parse_file()
{
	std::ifstream file(net_data_);

	if (!file.is_open())
	{
		std::cerr << "Error: Could not open .ini-file: " << net_data_ << "\n";
		return false;
	}

	topology_.clear();
	actFns_.clear();
	samples_.clear();
	uint64_t total_weights = 1;

	std::string section;
	std::string line;
	size_t line_no = 0;

	// ---------------------------------------------------------------------------------------------------
	// 								Parsing the .ini-file and collecting data
	// ---------------------------------------------------------------------------------------------------
	while (std::getline(file, line))
	{
		++line_no;

		// cutting off inline comments (# or ;)
		const size_t comment_pos = line.find_first_of("#;");

		if (comment_pos != std::string::npos)
			line = line.substr(0, comment_pos);

		line = trim(line);

		if (line.empty())
			continue;

		// Section detection ([net] | [samples])
		if (line.front() == '[' && line.back() == ']')
		{
			section = to_lower(trim(line.substr(1, line.size() - 2)));
			continue;
		}

		if (section == "net")
		{
			const size_t eq_pos = line.find('=');
			if (eq_pos == std::string::npos)
			{
				std::cerr << "Warning on line " << line_no << ": Missing '=' in [net]!\n";
				continue;
			}

			const std::string key = to_lower(trim(line.substr(0, eq_pos)));
			const std::string val = trim(line.substr(eq_pos + 1));
			std::istringstream iss(val);

			if (key == "topology")
			{
				size_t dim = 0;
				while (iss >> dim)
				{
					topology_.push_back(dim);
					total_weights *= dim;
				}
			}

			else if (key == "act_code")
			{
				short act_code			 = 0;
				Layer::Activation act_fn = Layer::Activation::Linear;

				while (iss >> act_code)
				{
					switch (act_code)
					{
						case 0:	 actFns_.push_back(Layer::Activation::ReLU); break;
						case 1:	 actFns_.push_back(Layer::Activation::Sigmoid); break;
						case 2:
						default: actFns_.push_back(Layer::Activation::Linear); break;
					}
				}
			}
		}

		else if (section == "samples")
		{
			const size_t arrow_pos = line.find("->");
			if (arrow_pos == std::string::npos)
			{
				std::cerr << "Warning on line " << line_no << ": Missing '->' in [samples]!\n";
				return false;
			}

			const std::string lhs = trim(line.substr(0, arrow_pos));
			const std::string rhs = trim(line.substr(arrow_pos + 2));

			// Sample s;
			Sample s;
			std::istringstream in_stream(lhs);
			std::istringstream out_stream(rhs);

			float v = 0.0f;
			while (in_stream >> v)
				s.inputs.push_back(v);

			while (out_stream >> v)
				s.targets.push_back(v);

			if (s.inputs.empty() || s.targets.empty())
			{
				std::cerr << "Error on line " << line_no << ": Empty input or target list!\n";
				return false;
			}

			samples_.push_back(std::move(s));
		}
	}

	// ---------------------------------------------------------------------------------------------------
	// 										Validation of the net
	// ---------------------------------------------------------------------------------------------------
	const size_t num_layers	  = topology_.size() - 1;
	const size_t samples_size = samples_.size();

	if (num_layers == 0 || samples_.empty())
	{
		std::cerr << "Error: Invalid topology or no samples loaded!\n";
		return false;
	}

	if (actFns_.empty() || actFns_.size() != num_layers)
	{
		std::cerr << "Error: Invalid topology, activation functions doesn't match the number of layers!\n";
		return false;
	}

	// Check sample dimensions against the first and last layer
	const size_t expected_in  = topology_.front();
	const size_t expected_out = topology_.back();

	for (size_t i = 0; i < samples_size; ++i)
	{
		if (samples_[i].inputs.size() != expected_in || samples_[i].targets.size() != expected_out)
		{
			std::cerr << "Error: Sample " << i << " does not match topology (" << expected_in << " -> " << expected_out << ")\n";
			return false;
		}
	}

	if (total_weights <= MAX_WEIGHTS) state_ |= FULL_OUT;

	return true;
}

/**
 * @brief Returns the copied `std::string` in which all characters are in lowercase.
 *
 * @param s The passed `std::string` by copy.
 * @return `std::string` The copied text in which all characters are in lowercase.
 */
std::string Net::to_lower(std::string s)
{
	for (char& c : s)
	{
		if (c >= 'A' && c <= 'Z') c += 32;
	}
	return s;
}

/**
 * @brief Trims leading and trailing whitespaces and returns the copied `std::string`.
 *
 * @param s The passed `std::string` by copy.
 * @return `std::string` The copied text trimmed of leading and trailing whitespaces.
 */
std::string Net::trim(const std::string& s)
{
	size_t start = 0, end = s.size();

	while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start])))
	{
		++start;
	}

	while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1])))
	{
		--end;
	}

	return s.substr(start, end - start);
}
