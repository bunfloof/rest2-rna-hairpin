set here [file dirname [info script]]
set mol [mol new [file join $here vmd loops_AB.pdb] waitfor all]
mol delrep 0 $mol

proc add_rep {mol selection style colour} {
  mol selection $selection
  mol representation $style
  mol color $colour
  mol material Opaque
  mol addrep $mol
}

add_rep $mol "noh and not name Na and not resid 5 to 8" "Licorice 0.3 16 16" "ColorID 6"
add_rep $mol "noh and not name Na and resid 5 to 8 and chain A" "Licorice 0.3 16 16" "ColorID 0"
add_rep $mol "noh and not name Na and resid 5 to 8 and chain B" "Licorice 0.3 16 16" "ColorID 3"
add_rep $mol "name OP1 OP2 O1P O2P" "VDW 0.35 20" "ColorID 1"
# As in userb.tcl, the B-factor flags Na+ within 0.30 nm of phosphate oxygen.
add_rep $mol "name Na and beta > 0.5" "VDW 0.9 24" "ColorID 11"
add_rep $mol "name Na and beta < 0.5 and within 7 of (not name Na)" "VDW 0.4 20" "ColorID 11"

display projection Orthographic
display depthcue off
axes location Off
color Display Background white
display resetview
