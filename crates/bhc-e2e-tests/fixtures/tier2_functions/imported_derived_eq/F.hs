module F (FP (..), fp0, P2 (..), E (..)) where
import Data.Word (Word64)
data FP = FP !Word64 !Word64 deriving (Eq, Ord)
fp0 :: FP
fp0 = FP 0 0
data P2 = P2 Int Int deriving (Eq, Show)
data E = E1 | E2 | E3 deriving (Eq, Show, Enum, Bounded)
