SELECT COUNT(*) FROM votes as v, posts as p, users as u WHERE v.UserId = u.Id AND p.OwnerUserId = u.Id AND p.CreationDate<='2013-07-22 18:37:27'::timestamp AND p.PostTypeId=2 AND u.Views>=9;
