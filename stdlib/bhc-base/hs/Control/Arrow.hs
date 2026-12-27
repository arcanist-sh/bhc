-- |
-- Module      : Control.Arrow
-- Description : Arrows, with functions and Kleisli arrows
-- License     : BSD-3-Clause
--
-- The arrow classes, their instances for functions and for 'Kleisli', and the
-- derived combinators, as base defines them.
module Control.Arrow
  ( Arrow (..)
  , Kleisli (..)
  , returnA
  , (^>>)
  , (>>^)
  , (>>>)
  , (<<<)
  , (<<^)
  , (^<<)
  , ArrowZero (..)
  , ArrowPlus (..)
  , ArrowChoice (..)
  , ArrowApply (..)
  , ArrowMonad (..)
  , leftApp
  , ArrowLoop (..)
  ) where

import Control.Applicative (Alternative (..))
import Control.Category (Category, (<<<), (>>>))
import qualified Control.Category as Cat
import Control.Monad (MonadPlus (..))
import Control.Monad.Fix (MonadFix (..))

infixr 5 <+>
infixr 3 ***
infixr 3 &&&
infixr 2 +++
infixr 2 |||
infixr 1 ^>>, >>^
infixr 1 ^<<, <<^

-- | Categories that functions lift into and that work beside other values.
-- Define 'arr' and one of 'first' and '***'.
class Category a => Arrow a where
  -- | Lift a function.
  arr :: (b -> c) -> a b c

  -- | Run the arrow on the first component of a pair.
  first :: a b c -> a (b, d) (c, d)
  first f = f *** Cat.id

  -- | Run the arrow on the second component of a pair.
  second :: a b c -> a (d, b) (d, c)
  second f = Cat.id *** f

  -- | One arrow on each component.
  (***) :: a b c -> a b' c' -> a (b, b') (c, c')
  f *** g = first f >>> arr swap >>> first g >>> arr swap
    where
      swap ~(x, y) = (y, x)

  -- | Both arrows on the same input.
  (&&&) :: a b c -> a b c' -> a b (c, c')
  f &&& g = arr (\b -> (b, b)) >>> f *** g

instance Arrow (->) where
  arr f = f
  first f = \ ~(x, y) -> (f x, y)
  second f = \ ~(x, y) -> (x, f y)
  f *** g = \ ~(x, y) -> (f x, g y)
  f &&& g = \x -> (f x, g x)

-- | Functions into a monad.
newtype Kleisli m a b = Kleisli { runKleisli :: a -> m b }

instance Monad m => Category (Kleisli m) where
  id = Kleisli return
  (Kleisli f) . (Kleisli g) = Kleisli (\b -> g b >>= f)

instance Monad m => Arrow (Kleisli m) where
  arr f = Kleisli (\x -> return (f x))
  first (Kleisli f) = Kleisli (\ ~(b, d) -> f b >>= \c -> return (c, d))
  second (Kleisli f) = Kleisli (\ ~(d, b) -> f b >>= \c -> return (d, c))

-- | The identity arrow.
returnA :: Arrow a => a b b
returnA = Cat.id

-- | A function before an arrow.
(^>>) :: Arrow a => (b -> c) -> a c d -> a b d
f ^>> a = arr f >>> a

-- | A function after an arrow.
(>>^) :: Arrow a => a b c -> (c -> d) -> a b d
a >>^ f = a >>> arr f

-- | A function before an arrow, right to left.
(<<^) :: Arrow a => a c d -> (b -> c) -> a b d
a <<^ f = a <<< arr f

-- | A function after an arrow, right to left.
(^<<) :: Arrow a => (c -> d) -> a b c -> a b d
f ^<< a = arr f <<< a

-- | Arrows that can fail.
class Arrow a => ArrowZero a where
  zeroArrow :: a b c

instance MonadPlus m => ArrowZero (Kleisli m) where
  zeroArrow = Kleisli (\_ -> mzero)

-- | Arrows with a choice between two results.
class ArrowZero a => ArrowPlus a where
  (<+>) :: a b c -> a b c -> a b c

instance MonadPlus m => ArrowPlus (Kleisli m) where
  Kleisli f <+> Kleisli g = Kleisli (\x -> f x `mplus` g x)

-- | Arrows that choose by an 'Either'. Define 'left' or '+++'.
class Arrow a => ArrowChoice a where
  -- | Run the arrow on a 'Left', and pass a 'Right' on.
  left :: a b c -> a (Either b d) (Either c d)
  left f = f +++ Cat.id

  -- | Run the arrow on a 'Right', and pass a 'Left' on.
  right :: a b c -> a (Either d b) (Either d c)
  right f = Cat.id +++ f

  -- | One arrow for each side.
  (+++) :: a b c -> a b' c' -> a (Either b b') (Either c c')
  f +++ g = left f >>> arr mirror >>> left g >>> arr mirror
    where
      mirror (Left x) = Right x
      mirror (Right y) = Left y

  -- | One arrow for each side, with one type of result.
  (|||) :: a b d -> a c d -> a (Either b c) d
  f ||| g = f +++ g >>> arr untag
    where
      untag (Left x) = x
      untag (Right y) = y

instance ArrowChoice (->) where
  left f = f +++ (\x -> x)
  right f = (\x -> x) +++ f
  f +++ g = either (\x -> Left (f x)) (\y -> Right (g y))
  f ||| g = either f g

instance Monad m => ArrowChoice (Kleisli m) where
  left f = f +++ arr (\x -> x)
  right f = arr (\x -> x) +++ f
  f +++ g = (f >>> arr Left) ||| (g >>> arr Right)
  Kleisli f ||| Kleisli g = Kleisli (either f g)

-- | Arrows that can run an arrow they are given.
class Arrow a => ArrowApply a where
  app :: a (a b c, b) c

instance ArrowApply (->) where
  app (f, x) = f x

instance Monad m => ArrowApply (Kleisli m) where
  app = Kleisli (\(Kleisli f, x) -> f x)

-- | The monad an 'ArrowApply' makes.
newtype ArrowMonad a b = ArrowMonad (a () b)

instance Arrow a => Functor (ArrowMonad a) where
  fmap f (ArrowMonad m) = ArrowMonad (m >>^ f)

instance Arrow a => Applicative (ArrowMonad a) where
  pure x = ArrowMonad (arr (const x))
  ArrowMonad f <*> ArrowMonad x = ArrowMonad (f &&& x >>> arr (\(g, y) -> g y))

instance ArrowApply a => Monad (ArrowMonad a) where
  ArrowMonad m >>= f =
    ArrowMonad (m >>> arr (\x -> let ArrowMonad h = f x in (h, ())) >>> app)

-- | 'left' by way of 'app'.
leftApp :: ArrowApply a => a b c -> a (Either b d) (Either c d)
leftApp f =
  arr ((\b -> (arr (\() -> b) >>> f >>> arr Left, ()))
    ||| (\d -> (arr (\() -> d) >>> arr Right, ()))) >>> app

-- | Arrows with a feedback loop: part of the result is part of the input.
class Arrow a => ArrowLoop a where
  loop :: a (b, d) (c, d) -> a b c

instance ArrowLoop (->) where
  loop f b = let (c, d) = f (b, d) in c

instance MonadFix m => ArrowLoop (Kleisli m) where
  loop (Kleisli f) = Kleisli (\x -> mfix (\ ~(_, d) -> f (x, d)) >>= \r -> return (fst r))
