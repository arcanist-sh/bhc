-- |
-- Module      : Control.DeepSeq.Lifted
-- Description : deepseq's NFData1 and NFData2
-- License     : BSD-3-Clause
--
-- An import of @Control.DeepSeq@ also imports these (the companion imports
-- of @bhc-lower@). bhc's 'rnf' forces any value fully, so the element
-- functions are applied where an instance uses them and the defaults are
-- 'rnf' itself.
module Control.DeepSeq.Lifted
  ( NFData1 (..)
  , rnf1
  , NFData2 (..)
  , rnf2
  ) where

import Control.DeepSeq (rnf)

-- | Full evaluation of a unary type constructor's values, given how to
-- evaluate its elements.
class NFData1 f where
  liftRnf :: (a -> ()) -> f a -> ()
  liftRnf _ x = rnf x

-- | 'liftRnf' with the elements' own 'rnf'.
rnf1 :: NFData1 f => f a -> ()
rnf1 = liftRnf rnf

-- | Full evaluation of a binary type constructor's values, given how to
-- evaluate both arguments.
class NFData2 p where
  liftRnf2 :: (a -> ()) -> (b -> ()) -> p a b -> ()
  liftRnf2 _ _ x = rnf x

-- | 'liftRnf2' with the arguments' own 'rnf'.
rnf2 :: NFData2 p => p a b -> ()
rnf2 = liftRnf2 rnf rnf

instance NFData1 Maybe where
  liftRnf _ Nothing = ()
  liftRnf r (Just x) = r x

instance NFData1 [] where
  liftRnf _ [] = ()
  liftRnf r (x : xs) = r x `seq` liftRnf r xs

instance NFData1 (Either a) where
  liftRnf _ (Left x) = rnf x
  liftRnf r (Right y) = r y

instance NFData2 Either where
  liftRnf2 l _ (Left x) = l x
  liftRnf2 _ r (Right y) = r y

instance NFData2 (,) where
  liftRnf2 l r (x, y) = l x `seq` r y
