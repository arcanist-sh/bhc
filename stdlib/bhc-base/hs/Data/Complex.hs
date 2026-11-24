-- |
-- Module      : Data.Complex
-- Description : Complex numbers
-- License     : BSD-3-Clause
--
-- Part of BHC's base library. The inverse trigonometric and hyperbolic
-- functions of 'Floating' are not defined for 'Complex' yet.
module Data.Complex
  ( Complex (..)
  , realPart
  , imagPart
  , mkPolar
  , cis
  , polar
  , magnitude
  , phase
  , conjugate
  ) where

infix 6 :+

-- | A complex number: its real part and its imaginary part.
data Complex a = !a :+ !a

realPart :: Complex a -> a
realPart (x :+ _) = x

imagPart :: Complex a -> a
imagPart (_ :+ y) = y

conjugate :: Num a => Complex a -> Complex a
conjugate (x :+ y) = x :+ negate y

-- | The complex number with this magnitude and phase.
mkPolar :: Floating a => a -> a -> Complex a
mkPolar r theta = (r * cos theta) :+ (r * sin theta)

-- | The complex number of magnitude 1 with this phase.
cis :: Floating a => a -> Complex a
cis theta = cos theta :+ sin theta

polar :: RealFloat a => Complex a -> (a, a)
polar z = (magnitude z, phase z)

magnitude :: RealFloat a => Complex a -> a
magnitude (x :+ y) = sqrt (x * x + y * y)

phase :: RealFloat a => Complex a -> a
phase (x :+ y) = if x == 0 && y == 0 then 0 else atan2 y x

instance Eq a => Eq (Complex a) where
  (a :+ b) == (c :+ d) = a == c && b == d

instance Show a => Show (Complex a) where
  show (x :+ y) = part (show x) ++ " :+ " ++ part (show y)
    where
      part s = case s of
        ('-' : _) -> "(" ++ s ++ ")"
        _ -> s

instance RealFloat a => Num (Complex a) where
  (x :+ y) + (x' :+ y') = (x + x') :+ (y + y')
  (x :+ y) - (x' :+ y') = (x - x') :+ (y - y')
  (x :+ y) * (x' :+ y') = (x * x' - y * y') :+ (x * y' + y * x')
  negate (x :+ y) = negate x :+ negate y
  abs z = magnitude z :+ 0
  signum z@(x :+ y)
    | x == 0 && y == 0 = 0 :+ 0
    | otherwise = let r = magnitude z in (x / r) :+ (y / r)
  fromInteger n = fromInteger n :+ 0

instance RealFloat a => Fractional (Complex a) where
  (x :+ y) / (x' :+ y') =
    let d = x' * x' + y' * y'
    in ((x * x' + y * y') / d) :+ ((y * x' - x * y') / d)
  fromRational r = fromRational r :+ 0

instance RealFloat a => Floating (Complex a) where
  pi = pi :+ 0
  exp (x :+ y) = let ex = exp x in (ex * cos y) :+ (ex * sin y)
  log z = log (magnitude z) :+ phase z
  sqrt z@(x :+ y)
    | x == 0 && y == 0 = 0 :+ 0
    | otherwise =
        let r = magnitude z
            u = sqrt ((r + abs x) / 2)
            v = abs y / (2 * u)
        in if x >= 0 then u :+ (if y < 0 then negate v else v)
           else v :+ (if y < 0 then negate u else u)
  sin (x :+ y) = (sin x * cosh y) :+ (cos x * sinh y)
  cos (x :+ y) = (cos x * cosh y) :+ negate (sin x * sinh y)
  tan z = sin z / cos z
  sinh (x :+ y) = (cos y * sinh x) :+ (sin y * cosh x)
  cosh (x :+ y) = (cos y * cosh x) :+ (sin y * sinh x)
  tanh z = sinh z / cosh z
